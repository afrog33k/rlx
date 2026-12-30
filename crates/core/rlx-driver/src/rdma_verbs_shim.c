/*
 * rdma_verbs_shim.c — Thin libibverbs / Apple librdma C shim for rlx-driver.
 *
 * Calling inline verbs helpers (ibv_post_send, ibv_post_recv, ibv_poll_cq,
 * ibv_reg_mr, ibv_modify_qp) in C against <infiniband/verbs.h> avoids ABI
 * struct-offset mismatches between Linux rdma-core and macOS librdma.
 */

#define _POSIX_C_SOURCE 200809L
#include <errno.h>
#include <infiniband/verbs.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define RLX_RDMA_OK 0
#define RLX_RDMA_RECV_EMPTY 0
#define RLX_RDMA_RECV_DATA 1
#define RLX_RDMA_ERR_INVAL -1000
#define RLX_RDMA_ERR_UNSUPPORTED -1001
#define RLX_RDMA_ERR_IO -1002
#define RLX_RDMA_ERR_RANGE -1003
#define RLX_RDMA_ERR_NOMEM -1004
#define RLX_RDMA_ERR_DEVICE -1005

#define WR_RX_BASE 0x10000ULL
#define WR_TX_DATA 0x20001ULL
#define WR_RDMA_OP 0x30001ULL

struct rlx_rdma_info {
    uint64_t heap_addr;
    uint64_t heap_len;
    uint32_t qpn;
    uint32_t heap_rkey;
    uint8_t gid[16];
    uint16_t lid;
    uint16_t _pad;
};

struct rlx_rdma_ep {
    struct ibv_context *ctx;
    struct ibv_pd *pd;
    struct ibv_cq *send_cq;
    struct ibv_cq *recv_cq;
    struct ibv_qp *qp;
    struct ibv_mr *slab_mr;
    struct ibv_mr *heap_mr;
    uint8_t *slab_ptr;
    size_t slab_bytes;
    uint32_t slot_bytes;
    uint32_t num_slots;
    uint32_t max_send_wr;
    uint32_t staging_bytes;
    uint32_t tx_cursor;
    int gid_index;
    int qp_type;
    enum ibv_mtu path_mtu;
    uint64_t remote_heap_addr;
    uint64_t remote_heap_len;
    uint32_t remote_heap_rkey;
    int connected;
};

static void set_err(char *err_buf, size_t err_cap, const char *msg) {
    if (!err_buf || err_cap == 0) return;
    snprintf(err_buf, err_cap, "%s", msg ? msg : "unknown error");
}

static enum ibv_mtu to_ibv_mtu(uint32_t mtu_bytes) {
    switch (mtu_bytes) {
        case 256:  return IBV_MTU_256;
        case 512:  return IBV_MTU_512;
        case 1024: return IBV_MTU_1024;
        case 2048: return IBV_MTU_2048;
        case 4096: return IBV_MTU_4096;
        default:   return IBV_MTU_1024;
    }
}

static int post_recv_slot(struct rlx_rdma_ep *ep, uint32_t slot_idx) {
    uint8_t *rx_base = ep->slab_ptr + (size_t)ep->num_slots * ep->slot_bytes;
    uint8_t *slot_ptr = rx_base + (size_t)slot_idx * ep->slot_bytes;
    struct ibv_sge sge;
    memset(&sge, 0, sizeof(sge));
    sge.addr = (uintptr_t)slot_ptr;
    sge.length = ep->slot_bytes;
    sge.lkey = ep->slab_mr->lkey;

    struct ibv_recv_wr wr, *bad = NULL;
    memset(&wr, 0, sizeof(wr));
    wr.wr_id = WR_RX_BASE + (uint64_t)slot_idx;
    wr.sg_list = &sge;
    wr.num_sge = 1;
    if (ibv_post_recv(ep->qp, &wr, &bad) != 0) {
        return RLX_RDMA_ERR_IO;
    }
    return RLX_RDMA_OK;
}

static int wait_send_cq(struct rlx_rdma_ep *ep) {
    struct ibv_wc wc;
    struct timespec start, now;
    clock_gettime(CLOCK_MONOTONIC, &start);
    for (;;) {
        int n = ibv_poll_cq(ep->send_cq, 1, &wc);
        if (n < 0) {
            fprintf(stderr, "[rlx-rdma-shim] send ibv_poll_cq failed rc=%d\n", n);
            return RLX_RDMA_ERR_IO;
        }
        if (n == 0) {
            clock_gettime(CLOCK_MONOTONIC, &now);
            long elapsed_s = (long)(now.tv_sec - start.tv_sec);
            if (elapsed_s >= 15L) {
                fprintf(stderr, "[rlx-rdma-shim] wait_send_cq timed out after 15s\n");
                return RLX_RDMA_ERR_IO;
            }
            continue;
        }
        if (wc.status != IBV_WC_SUCCESS) {
            fprintf(
                stderr,
                "[rlx-rdma-shim] send CQE error status=%d vendor_err=0x%x opcode=%d\n",
                (int)wc.status,
                (unsigned)wc.vendor_err,
                (int)wc.opcode
            );
            return RLX_RDMA_ERR_IO;
        }
        return RLX_RDMA_OK;
    }
}

int rlx_rdma_list_devices(char *out_buf, size_t out_cap) {
    if (!out_buf || out_cap == 0) return RLX_RDMA_ERR_INVAL;
    out_buf[0] = '\0';

    int num = 0;
    struct ibv_device **list = ibv_get_device_list(&num);
    if (!list) {
        if (errno == ENOSYS || errno == ENOENT || errno == 0) {
            return 0;
        }
        return RLX_RDMA_ERR_DEVICE;
    }

    size_t used = 0;
    int count = 0;
    for (int i = 0; i < num && list[i]; i++) {
        const char *name = ibv_get_device_name(list[i]);
        if (!name || !name[0]) continue;
        size_t nlen = strlen(name);
        if (used + nlen + 2 >= out_cap) break;
        if (count > 0) {
            out_buf[used++] = '\n';
        }
        memcpy(out_buf + used, name, nlen);
        used += nlen;
        out_buf[used] = '\0';
        count++;
    }
    ibv_free_device_list(list);
    return count;
}

void rlx_rdma_close(struct rlx_rdma_ep *ep) {
    if (!ep) return;
    if (ep->qp) ibv_destroy_qp(ep->qp);
    if (ep->send_cq) ibv_destroy_cq(ep->send_cq);
    if (ep->recv_cq) ibv_destroy_cq(ep->recv_cq);
    if (ep->heap_mr) ibv_dereg_mr(ep->heap_mr);
    if (ep->slab_mr) ibv_dereg_mr(ep->slab_mr);
    if (ep->pd) ibv_dealloc_pd(ep->pd);
    if (ep->ctx) ibv_close_device(ep->ctx);
    free(ep->slab_ptr);
    free(ep);
}

struct rlx_rdma_ep *rlx_rdma_open(
    const char *dev_name,
    int gid_index,
    int qp_type_flag,
    uint32_t mtu_bytes,
    uint32_t q_depth,
    uint32_t slot_bytes,
    uint32_t num_slots,
    void *heap_ptr,
    size_t heap_len,
    struct rlx_rdma_info *out_info,
    char *err_buf,
    size_t err_cap
) {
    if (!out_info || slot_bytes < 64 || num_slots == 0 || q_depth == 0) {
        set_err(err_buf, err_cap, "invalid rdma open parameters");
        return NULL;
    }

    int num_devs = 0;
    struct ibv_device **list = ibv_get_device_list(&num_devs);
    if (!list || num_devs <= 0) {
        if (list) ibv_free_device_list(list);
        set_err(err_buf, err_cap, "no RDMA devices returned by ibv_get_device_list");
        return NULL;
    }

    struct ibv_device *chosen = NULL;
    if (!dev_name || dev_name[0] == '\0') {
        chosen = list[0];
    } else {
        for (int i = 0; i < num_devs && list[i]; i++) {
            const char *nm = ibv_get_device_name(list[i]);
            if (nm && strcmp(nm, dev_name) == 0) {
                chosen = list[i];
                break;
            }
        }
    }
    if (!chosen) {
        ibv_free_device_list(list);
        set_err(err_buf, err_cap, "requested RDMA device not found");
        return NULL;
    }

    struct ibv_context *ctx = ibv_open_device(chosen);
    ibv_free_device_list(list);
    if (!ctx) {
        set_err(err_buf, err_cap, "ibv_open_device failed");
        return NULL;
    }

    struct rlx_rdma_ep *ep = (struct rlx_rdma_ep *)calloc(1, sizeof(*ep));
    if (!ep) {
        ibv_close_device(ctx);
        set_err(err_buf, err_cap, "calloc rlx_rdma_ep failed");
        return NULL;
    }

    ep->ctx = ctx;
    ep->gid_index = gid_index;
    ep->qp_type = (qp_type_flag == 0) ? (int)IBV_QPT_RC : (int)IBV_QPT_UC;
    ep->path_mtu = to_ibv_mtu(mtu_bytes);
    ep->slot_bytes = slot_bytes;
    ep->num_slots = num_slots;
    ep->max_send_wr = q_depth;
    ep->staging_bytes = (slot_bytes >= 65536u) ? slot_bytes : 65536u;

    ep->pd = ibv_alloc_pd(ep->ctx);
    if (!ep->pd) {
        set_err(err_buf, err_cap, "ibv_alloc_pd failed");
        rlx_rdma_close(ep);
        return NULL;
    }

    int cq_cap = (int)((q_depth > num_slots ? q_depth : num_slots) * 2u + 8u);
    if (cq_cap < 1024) cq_cap = 1024;
    ep->send_cq = ibv_create_cq(ep->ctx, cq_cap, NULL, NULL, 0);
    ep->recv_cq = ibv_create_cq(ep->ctx, cq_cap, NULL, NULL, 0);
    if (!ep->send_cq || !ep->recv_cq) {
        set_err(err_buf, err_cap, "ibv_create_cq failed");
        rlx_rdma_close(ep);
        return NULL;
    }

    struct ibv_qp_init_attr ia;
    memset(&ia, 0, sizeof(ia));
    ia.qp_type = (enum ibv_qp_type)ep->qp_type;
    ia.send_cq = ep->send_cq;
    ia.recv_cq = ep->recv_cq;
    ia.cap.max_send_wr = q_depth;
    ia.cap.max_recv_wr = (num_slots > q_depth) ? num_slots : q_depth;
    ia.cap.max_send_sge = 1;
    ia.cap.max_recv_sge = 1;
    ep->qp = ibv_create_qp(ep->pd, &ia);
    if (!ep->qp) {
        set_err(err_buf, err_cap, "ibv_create_qp failed");
        rlx_rdma_close(ep);
        return NULL;
    }

    unsigned int mr_access = (ep->qp_type == (int)IBV_QPT_UC)
        ? (unsigned int)IBV_ACCESS_LOCAL_WRITE
        : (unsigned int)(IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ);

    struct ibv_qp_attr qa;
    memset(&qa, 0, sizeof(qa));
    qa.qp_state = IBV_QPS_INIT;
    qa.pkey_index = 0;
    qa.port_num = 1;
    qa.qp_access_flags = (int)mr_access;
    if (ibv_modify_qp(
            ep->qp,
            &qa,
            IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS
        ) != 0) {
        set_err(err_buf, err_cap, "ibv_modify_qp(INIT) failed");
        rlx_rdma_close(ep);
        return NULL;
    }

    size_t slab_raw = (size_t)(2u * num_slots) * (size_t)slot_bytes + (size_t)ep->staging_bytes;
    ep->slab_bytes = (slab_raw + 16383u) & ~(size_t)16383u;
    void *slab_mem = NULL;
    if (posix_memalign(&slab_mem, 16384, ep->slab_bytes) != 0 || !slab_mem) {
        set_err(err_buf, err_cap, "posix_memalign slab failed");
        rlx_rdma_close(ep);
        return NULL;
    }
    memset(slab_mem, 0, ep->slab_bytes);
    ep->slab_ptr = (uint8_t *)slab_mem;

    ep->slab_mr = (ibv_reg_mr)(ep->pd, ep->slab_ptr, ep->slab_bytes, (int)mr_access);
    if (!ep->slab_mr) {
        set_err(err_buf, err_cap, "ibv_reg_mr(slab) failed");
        rlx_rdma_close(ep);
        return NULL;
    }

    if (heap_ptr && heap_len > 0) {
        ep->heap_mr = (ibv_reg_mr)(ep->pd, heap_ptr, heap_len, (int)mr_access);
        /*
         * Gracefully allow NULL heap_mr (e.g. if heap_len exceeds a device's
         * max_mr_size such as Apple librdma's ~15 MiB cap); caller falls back
         * cleanly to two-sided PUT/GET slots when heap_rkey == 0.
         */
    }

    union ibv_gid my_gid;
    memset(&my_gid, 0, sizeof(my_gid));
    if (ibv_query_gid(ep->ctx, 1, gid_index, &my_gid) != 0) {
        set_err(err_buf, err_cap, "ibv_query_gid failed");
        rlx_rdma_close(ep);
        return NULL;
    }

    struct ibv_port_attr pa;
    memset(&pa, 0, sizeof(pa));
    int have_port_attr = (ibv_query_port(ep->ctx, 1, &pa) == 0);

    memset(out_info, 0, sizeof(*out_info));
    out_info->qpn = ep->qp->qp_num;
    memcpy(out_info->gid, my_gid.raw, 16);
    if (have_port_attr) {
        out_info->lid = pa.lid;
    }
    if (ep->heap_mr) {
        out_info->heap_addr = (uint64_t)(uintptr_t)heap_ptr;
        out_info->heap_rkey = ep->heap_mr->rkey;
        out_info->heap_len = (uint64_t)heap_len;
    }
    return ep;
}

int rlx_rdma_connect(
    struct rlx_rdma_ep *ep,
    const struct rlx_rdma_info *remote,
    char *err_buf,
    size_t err_cap
) {
    if (!ep || !remote) {
        set_err(err_buf, err_cap, "null argument to rlx_rdma_connect");
        return RLX_RDMA_ERR_INVAL;
    }

    struct ibv_qp_attr qa;
    memset(&qa, 0, sizeof(qa));
    qa.qp_state = IBV_QPS_RTR;
    qa.cur_qp_state = IBV_QPS_INIT;
    qa.path_mtu = ep->path_mtu;
    qa.dest_qp_num = remote->qpn;
    qa.rq_psn = 7;
    qa.max_dest_rd_atomic = (ep->qp_type == (int)IBV_QPT_RC) ? 1 : 0;
    qa.min_rnr_timer = (ep->qp_type == (int)IBV_QPT_RC) ? 12 : 0;
    qa.ah_attr.dlid = remote->lid;
    qa.ah_attr.port_num = 1;
    qa.ah_attr.is_global = 1;
    qa.ah_attr.grh.sgid_index = (uint8_t)ep->gid_index;
    qa.ah_attr.grh.hop_limit = 1;
    memcpy(qa.ah_attr.grh.dgid.raw, remote->gid, 16);

    int full_rtr = IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN |
                   IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER;
    int min_rtr = IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN | IBV_QP_RQ_PSN;
    if (ep->qp_type == (int)IBV_QPT_UC) {
        if (ibv_modify_qp(ep->qp, &qa, min_rtr) != 0) {
            set_err(err_buf, err_cap, "ibv_modify_qp(RTR UC) failed");
            return RLX_RDMA_ERR_IO;
        }
    } else if (ibv_modify_qp(ep->qp, &qa, full_rtr) != 0) {
        if (ibv_modify_qp(ep->qp, &qa, min_rtr) != 0) {
            set_err(err_buf, err_cap, "ibv_modify_qp(RTR) failed");
            return RLX_RDMA_ERR_IO;
        }
    }

    memset(&qa, 0, sizeof(qa));
    qa.qp_state = IBV_QPS_RTS;
    qa.sq_psn = 7;
    qa.timeout = 14;
    qa.retry_cnt = 7;
    qa.rnr_retry = 7;
    qa.max_rd_atomic = 1;
    int full_rts = IBV_QP_STATE | IBV_QP_SQ_PSN | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT |
                   IBV_QP_RNR_RETRY | (ep->qp_type == (int)IBV_QPT_RC ? IBV_QP_MAX_QP_RD_ATOMIC : 0);
    int min_rts = IBV_QP_STATE | IBV_QP_SQ_PSN;
    if (ibv_modify_qp(ep->qp, &qa, full_rts) != 0) {
        if (ibv_modify_qp(ep->qp, &qa, min_rts) != 0) {
            set_err(err_buf, err_cap, "ibv_modify_qp(RTS) failed");
            return RLX_RDMA_ERR_IO;
        }
    }

    for (uint32_t i = 0; i < ep->num_slots; i++) {
        if (post_recv_slot(ep, i) != RLX_RDMA_OK) {
            set_err(err_buf, err_cap, "post_recv after RTS failed");
            return RLX_RDMA_ERR_IO;
        }
    }

    ep->remote_heap_addr = remote->heap_addr;
    ep->remote_heap_rkey = remote->heap_rkey;
    ep->remote_heap_len = remote->heap_len;
    ep->connected = 1;
    return RLX_RDMA_OK;
}

int rlx_rdma_send_slot(struct rlx_rdma_ep *ep, const void *data, uint32_t len) {
    if (!ep || !ep->connected || (!data && len > 0) || len > ep->slot_bytes) {
        return RLX_RDMA_ERR_INVAL;
    }
    uint32_t wire_len = (len < 64u) ? 64u : ((len + 3u) & ~3u);
    if (wire_len > ep->slot_bytes) {
        return RLX_RDMA_ERR_INVAL;
    }
    uint32_t slot = ep->tx_cursor % ep->num_slots;
    ep->tx_cursor++;
    uint8_t *tx_ptr = ep->slab_ptr + (size_t)slot * ep->slot_bytes;
    if (len > 0) {
        memcpy(tx_ptr, data, len);
    }
    if (wire_len > len) {
        memset(tx_ptr + len, 0, wire_len - len);
    }

    struct ibv_sge sge;
    memset(&sge, 0, sizeof(sge));
    sge.addr = (uintptr_t)tx_ptr;
    sge.length = wire_len;
    sge.lkey = ep->slab_mr->lkey;

    struct ibv_send_wr wr, *bad = NULL;
    memset(&wr, 0, sizeof(wr));
    wr.wr_id = WR_TX_DATA;
    wr.sg_list = &sge;
    wr.num_sge = 1;
    wr.opcode = IBV_WR_SEND;
    wr.send_flags = IBV_SEND_SIGNALED;
    if (ibv_post_send(ep->qp, &wr, &bad) != 0) {
        return RLX_RDMA_ERR_IO;
    }
    return wait_send_cq(ep);
}

static int drain_send_cq(
    struct rlx_rdma_ep *ep,
    uint32_t *in_flight,
    uint32_t target_max_in_flight
) {
    struct ibv_wc wcs[16];
    struct timespec start, now;
    clock_gettime(CLOCK_MONOTONIC, &start);
    while (*in_flight > target_max_in_flight) {
        int n = ibv_poll_cq(ep->send_cq, 16, wcs);
        if (n < 0) {
            fprintf(stderr, "[rlx-rdma-shim] send ibv_poll_cq failed rc=%d\n", n);
            return RLX_RDMA_ERR_IO;
        }
        if (n == 0) {
            clock_gettime(CLOCK_MONOTONIC, &now);
            long elapsed_s = (long)(now.tv_sec - start.tv_sec);
            if (elapsed_s >= 15L) {
                fprintf(
                    stderr,
                    "[rlx-rdma-shim] drain_send_cq timed out after 15s (in_flight=%u)\n",
                    *in_flight
                );
                return RLX_RDMA_ERR_IO;
            }
            continue;
        }
        int err = 0;
        for (int k = 0; k < n; k++) {
            if (*in_flight > 0u) {
                (*in_flight)--;
            }
            if (wcs[k].status != IBV_WC_SUCCESS && !err) {
                fprintf(
                    stderr,
                    "[rlx-rdma-shim] send CQE error status=%d vendor_err=0x%x opcode=%d\n",
                    (int)wcs[k].status,
                    (unsigned)wcs[k].vendor_err,
                    (int)wcs[k].opcode
                );
                err = 1;
            }
        }
        if (err) {
            return RLX_RDMA_ERR_IO;
        }
        clock_gettime(CLOCK_MONOTONIC, &start);
    }
    return RLX_RDMA_OK;
}

int rlx_rdma_send_frames(
    struct rlx_rdma_ep *ep,
    const void *const *ptrs,
    const uint32_t *lens,
    uint32_t count
) {
    if (!ep || !ep->connected) {
        return RLX_RDMA_ERR_INVAL;
    }
    if (count == 0u) {
        return RLX_RDMA_OK;
    }
    if (!ptrs || !lens) {
        return RLX_RDMA_ERR_INVAL;
    }

    uint32_t cap = (ep->max_send_wr < ep->num_slots) ? ep->max_send_wr : ep->num_slots;
    uint32_t window = cap / 2u;
    if (window > 16u) window = 16u;
    if (window == 0u) window = 1u;

    uint32_t in_flight = 0u;
    for (uint32_t i = 0u; i < count; i++) {
        uint32_t len = lens[i];
        const void *data = ptrs[i];
        if ((!data && len > 0u) || len > ep->slot_bytes) {
            (void)drain_send_cq(ep, &in_flight, 0u);
            return RLX_RDMA_ERR_INVAL;
        }
        uint32_t wire_len = (len < 64u) ? 64u : ((len + 3u) & ~3u);
        if (wire_len > ep->slot_bytes) {
            (void)drain_send_cq(ep, &in_flight, 0u);
            return RLX_RDMA_ERR_INVAL;
        }

        uint32_t slot = ep->tx_cursor % ep->num_slots;
        ep->tx_cursor++;
        uint8_t *tx_ptr = ep->slab_ptr + (size_t)slot * ep->slot_bytes;
        if (len > 0u) {
            memcpy(tx_ptr, data, len);
        }
        if (wire_len > len) {
            memset(tx_ptr + len, 0, wire_len - len);
        }

        struct ibv_sge sge;
        memset(&sge, 0, sizeof(sge));
        sge.addr = (uintptr_t)tx_ptr;
        sge.length = wire_len;
        sge.lkey = ep->slab_mr->lkey;

        struct ibv_send_wr wr, *bad = NULL;
        memset(&wr, 0, sizeof(wr));
        wr.wr_id = WR_TX_DATA;
        wr.sg_list = &sge;
        wr.num_sge = 1;
        wr.opcode = IBV_WR_SEND;
        /* Signal every WR so Apple librdma maintains 1:1 send CQ accounting. */
        wr.send_flags = IBV_SEND_SIGNALED;

        if (ibv_post_send(ep->qp, &wr, &bad) != 0) {
            fprintf(
                stderr,
                "[rlx-rdma-shim] send_frames ibv_post_send failed idx=%u in_flight=%u errno=%d\n",
                i,
                in_flight,
                errno
            );
            (void)drain_send_cq(ep, &in_flight, 0u);
            return RLX_RDMA_ERR_IO;
        }
        in_flight++;
        if (in_flight >= window) {
            int rc = drain_send_cq(ep, &in_flight, window - 1u);
            if (rc != RLX_RDMA_OK) {
                (void)drain_send_cq(ep, &in_flight, 0u);
                return rc;
            }
        }
    }

    return drain_send_cq(ep, &in_flight, 0u);
}

int rlx_rdma_poll_recv(
    struct rlx_rdma_ep *ep,
    void *out_buf,
    uint32_t out_cap,
    uint32_t *out_len
) {
    if (!ep || !out_buf || !out_len) return RLX_RDMA_ERR_INVAL;
    *out_len = 0;

    struct ibv_wc wc;
    int n = ibv_poll_cq(ep->recv_cq, 1, &wc);
    if (n < 0) return RLX_RDMA_ERR_IO;
    if (n == 0) return RLX_RDMA_RECV_EMPTY;
    if (wc.status != IBV_WC_SUCCESS) {
        fprintf(
            stderr,
            "[rlx-rdma-shim] recv CQE error status=%d vendor_err=0x%x opcode=%d wr_id=0x%llx byte_len=%u\n",
            (int)wc.status,
            (unsigned)wc.vendor_err,
            (int)wc.opcode,
            (unsigned long long)wc.wr_id,
            (unsigned)wc.byte_len
        );
        return RLX_RDMA_ERR_IO;
    }
    if (wc.wr_id < WR_RX_BASE) return RLX_RDMA_ERR_IO;

    uint32_t slot = (uint32_t)(wc.wr_id - WR_RX_BASE);
    if (slot >= ep->num_slots) return RLX_RDMA_ERR_IO;

    uint32_t blen = wc.byte_len;
    if (blen > ep->slot_bytes || blen > out_cap) {
        (void)post_recv_slot(ep, slot);
        return RLX_RDMA_ERR_RANGE;
    }

    uint8_t *rx_base = ep->slab_ptr + (size_t)ep->num_slots * ep->slot_bytes;
    if (blen > 0) {
        memcpy(out_buf, rx_base + (size_t)slot * ep->slot_bytes, blen);
    }
    *out_len = blen;
    if (post_recv_slot(ep, slot) != RLX_RDMA_OK) {
        return RLX_RDMA_ERR_IO;
    }
    return RLX_RDMA_RECV_DATA;
}

int rlx_rdma_write(
    struct rlx_rdma_ep *ep,
    uint64_t remote_offset,
    const void *src,
    uint32_t len
) {
    if (!ep || !ep->connected || (!src && len > 0)) return RLX_RDMA_ERR_INVAL;
    if (remote_offset > ep->remote_heap_len ||
        (uint64_t)len > ep->remote_heap_len - remote_offset) {
        return RLX_RDMA_ERR_RANGE;
    }
    if (ep->remote_heap_addr == 0) return RLX_RDMA_ERR_UNSUPPORTED;

    uint8_t *staging = ep->slab_ptr + (size_t)(2u * ep->num_slots) * ep->slot_bytes;
    const uint8_t *p = (const uint8_t *)src;
    uint32_t off = 0;
    while (off < len) {
        uint32_t chunk = len - off;
        if (chunk > ep->staging_bytes) chunk = ep->staging_bytes;
        memcpy(staging, p + off, chunk);

        struct ibv_sge sge;
        memset(&sge, 0, sizeof(sge));
        sge.addr = (uintptr_t)staging;
        sge.length = chunk;
        sge.lkey = ep->slab_mr->lkey;

        struct ibv_send_wr wr, *bad = NULL;
        memset(&wr, 0, sizeof(wr));
        wr.wr_id = WR_RDMA_OP;
        wr.sg_list = &sge;
        wr.num_sge = 1;
        wr.opcode = IBV_WR_RDMA_WRITE;
        wr.send_flags = IBV_SEND_SIGNALED;
        wr.wr.rdma.remote_addr = ep->remote_heap_addr + remote_offset + (uint64_t)off;
        wr.wr.rdma.rkey = ep->remote_heap_rkey;
        if (ibv_post_send(ep->qp, &wr, &bad) != 0) return RLX_RDMA_ERR_IO;
        int rc = wait_send_cq(ep);
        if (rc != RLX_RDMA_OK) return rc;
        off += chunk;
    }
    return RLX_RDMA_OK;
}

int rlx_rdma_read(
    struct rlx_rdma_ep *ep,
    uint64_t remote_offset,
    void *dst,
    uint32_t len
) {
    if (!ep || !ep->connected || (!dst && len > 0)) return RLX_RDMA_ERR_INVAL;
    if (ep->qp_type != (int)IBV_QPT_RC || ep->remote_heap_addr == 0) {
        return RLX_RDMA_ERR_UNSUPPORTED;
    }
    if (remote_offset > ep->remote_heap_len ||
        (uint64_t)len > ep->remote_heap_len - remote_offset) {
        return RLX_RDMA_ERR_RANGE;
    }

    uint8_t *staging = ep->slab_ptr + (size_t)(2u * ep->num_slots) * ep->slot_bytes;
    uint8_t *p = (uint8_t *)dst;
    uint32_t off = 0;
    while (off < len) {
        uint32_t chunk = len - off;
        if (chunk > ep->staging_bytes) chunk = ep->staging_bytes;

        struct ibv_sge sge;
        memset(&sge, 0, sizeof(sge));
        sge.addr = (uintptr_t)staging;
        sge.length = chunk;
        sge.lkey = ep->slab_mr->lkey;

        struct ibv_send_wr wr, *bad = NULL;
        memset(&wr, 0, sizeof(wr));
        wr.wr_id = WR_RDMA_OP;
        wr.sg_list = &sge;
        wr.num_sge = 1;
        wr.opcode = IBV_WR_RDMA_READ;
        wr.send_flags = IBV_SEND_SIGNALED;
        wr.wr.rdma.remote_addr = ep->remote_heap_addr + remote_offset + (uint64_t)off;
        wr.wr.rdma.rkey = ep->remote_heap_rkey;
        if (ibv_post_send(ep->qp, &wr, &bad) != 0) return RLX_RDMA_ERR_IO;
        int rc = wait_send_cq(ep);
        if (rc != RLX_RDMA_OK) return rc;
        memcpy(p + off, staging, chunk);
        off += chunk;
    }
    return RLX_RDMA_OK;
}
