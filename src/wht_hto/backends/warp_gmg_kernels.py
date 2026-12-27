"""NVIDIA Warp (warp-lang) FP64 CPU/CUDA kernels for Matrix-Free 3D Geometric Multigrid (GMG).

All kernels run cleanly on Warp ``"cpu"`` today and compile directly to NVIDIA CUDA
(``"cuda:0"``) with zero code changes when deployed on a GPU host. When ``warp-lang`` is
unavailable, every wrapper falls back transparently to exact FP64 NumPy execution.

Optimization status (see ``docs/WARP_PYFANTOM_MEMORY_STRATEGY.md`` & ``docs/GPU_GMG_PORTING_GUIDE.md``):
- Phase G2 / W1 (DONE): Atomic-free, zero-``edofs`` node-centric H8 gather kernel
  (``_gmg_h8_matvec_gather_kernel``) plus device-resident CSR matvec, mask, residual,
  AXPY, and prolong-add kernels eliminating per-level host copies inside the cycle.
- TODO(GPU Phase G3 / W4): Add mixed-precision FP32 V/W-cycle smoothing/transfer buffers
  feeding the FP64 outer PCG loop to double GPU memory bandwidth.
- TODO(GPU Phase G4 / W4): Capture the entire GMG V/W-cycle kernel sequence in a CUDA Graph
  (``wp.capture_begin`` / ``wp.capture_end``) to eliminate per-level launch latency.
"""
from __future__ import annotations

import numpy as np

from wht_hto.backends.warp_backend import HAS_WARP, ensure_warp_initialized

if HAS_WARP:
    import warp as wp  # type: ignore

    @wp.kernel
    def _gmg_damped_block_jacobi_kernel(
        u_in: wp.array(dtype=wp.float64),
        r_in: wp.array(dtype=wp.float64),
        b_inv: wp.array(dtype=wp.float64),
        active_mask: wp.array(dtype=wp.int32),
        u_out: wp.array(dtype=wp.float64),
        omega: wp.float64,
    ):
        """Apply one damped 3x3 nodal Block-Jacobi smoothing step per node in FP64."""
        n = wp.tid()
        base = 3 * n
        bbase = 9 * n
        a0 = active_mask[base + 0]
        a1 = active_mask[base + 1]
        a2 = active_mask[base + 2]
        r0 = r_in[base + 0]
        r1 = r_in[base + 1]
        r2 = r_in[base + 2]
        if a0 != 0:
            z0 = b_inv[bbase + 0] * r0 + b_inv[bbase + 1] * r1 + b_inv[bbase + 2] * r2
            u_out[base + 0] = u_in[base + 0] + omega * z0
        else:
            u_out[base + 0] = wp.float64(0.0)
        if a1 != 0:
            z1 = b_inv[bbase + 3] * r0 + b_inv[bbase + 4] * r1 + b_inv[bbase + 5] * r2
            u_out[base + 1] = u_in[base + 1] + omega * z1
        else:
            u_out[base + 1] = wp.float64(0.0)
        if a2 != 0:
            z2 = b_inv[bbase + 6] * r0 + b_inv[bbase + 7] * r1 + b_inv[bbase + 8] * r2
            u_out[base + 2] = u_in[base + 2] + omega * z2
        else:
            u_out[base + 2] = wp.float64(0.0)

    @wp.kernel
    def _gmg_prolong_3d_kernel(
        u_c: wp.array(dtype=wp.float64),
        u_f: wp.array(dtype=wp.float64),
        ncx: wp.int32,
        ncy: wp.int32,
        ncz: wp.int32,
        nfx: wp.int32,
        nfy: wp.int32,
        nfz: wp.int32,
        cx_flag: wp.int32,
        cy_flag: wp.int32,
        cz_flag: wp.int32,
    ):
        """Exact separable 3D trilinear prolongation (1 thread per fine node, atomic-free)."""
        tid = wp.tid()
        fyz = nfy * nfz
        ix = tid // fyz
        rem = tid - ix * fyz
        iy = rem // nfz
        iz = rem - iy * nfz

        if cx_flag != 0:
            ix0 = ix // 2
            ix1 = ix0 + (ix - 2 * ix0)
            wx1 = wp.float64(0.5) * wp.float64(ix - 2 * ix0)
        else:
            ix0 = ix
            ix1 = ix
            wx1 = wp.float64(0.0)
        wx0 = wp.float64(1.0) - wx1

        if cy_flag != 0:
            iy0 = iy // 2
            iy1 = iy0 + (iy - 2 * iy0)
            wy1 = wp.float64(0.5) * wp.float64(iy - 2 * iy0)
        else:
            iy0 = iy
            iy1 = iy
            wy1 = wp.float64(0.0)
        wy0 = wp.float64(1.0) - wy1

        if cz_flag != 0:
            iz0 = iz // 2
            iz1 = iz0 + (iz - 2 * iz0)
            wz1 = wp.float64(0.5) * wp.float64(iz - 2 * iz0)
        else:
            iz0 = iz
            iz1 = iz
            wz1 = wp.float64(0.0)
        wz0 = wp.float64(1.0) - wz1

        # Clamp upper indices safely (weight is 0.0 when ix0 == ncx - 1)
        if ix1 >= ncx:
            ix1 = ncx - 1
        if iy1 >= ncy:
            iy1 = ncy - 1
        if iz1 >= ncz:
            iz1 = ncz - 1

        cyz = ncy * ncz
        fbase = 3 * tid
        for comp in range(3):
            v = wp.float64(0.0)
            v += (wx0 * wy0 * wz0) * u_c[3 * (ix0 * cyz + iy0 * ncz + iz0) + comp]
            if cz_flag != 0 and iz1 != iz0:
                v += (wx0 * wy0 * wz1) * u_c[3 * (ix0 * cyz + iy0 * ncz + iz1) + comp]
            if cy_flag != 0 and iy1 != iy0:
                v += (wx0 * wy1 * wz0) * u_c[3 * (ix0 * cyz + iy1 * ncz + iz0) + comp]
                if cz_flag != 0 and iz1 != iz0:
                    v += (wx0 * wy1 * wz1) * u_c[3 * (ix0 * cyz + iy1 * ncz + iz1) + comp]
            if cx_flag != 0 and ix1 != ix0:
                v += (wx1 * wy0 * wz0) * u_c[3 * (ix1 * cyz + iy0 * ncz + iz0) + comp]
                if cz_flag != 0 and iz1 != iz0:
                    v += (wx1 * wy0 * wz1) * u_c[3 * (ix1 * cyz + iy0 * ncz + iz1) + comp]
                if cy_flag != 0 and iy1 != iy0:
                    v += (wx1 * wy1 * wz0) * u_c[3 * (ix1 * cyz + iy1 * ncz + iz0) + comp]
                    if cz_flag != 0 and iz1 != iz0:
                        v += (wx1 * wy1 * wz1) * u_c[3 * (ix1 * cyz + iy1 * ncz + iz1) + comp]
            u_f[fbase + comp] = v

    @wp.kernel
    def _gmg_restrict_3d_kernel(
        r_f: wp.array(dtype=wp.float64),
        r_c: wp.array(dtype=wp.float64),
        ncx: wp.int32,
        ncy: wp.int32,
        ncz: wp.int32,
        nfx: wp.int32,
        nfy: wp.int32,
        nfz: wp.int32,
        cx_flag: wp.int32,
        cy_flag: wp.int32,
        cz_flag: wp.int32,
    ):
        """Exact algebraic adjoint restriction ``R = P^T`` (1 thread per coarse node, atomic-free)."""
        tid = wp.tid()
        cyz = ncy * ncz
        cx = tid // cyz
        rem = tid - cx * cyz
        cy = rem // ncz
        cz = rem - cy * ncz

        fyz = nfy * nfz
        cbase = 3 * tid

        dx_lo = -1 if cx_flag != 0 else 0
        dx_hi = 1 if cx_flag != 0 else 0
        dy_lo = -1 if cy_flag != 0 else 0
        dy_hi = 1 if cy_flag != 0 else 0
        dz_lo = -1 if cz_flag != 0 else 0
        dz_hi = 1 if cz_flag != 0 else 0

        cx_f = 2 * cx if cx_flag != 0 else cx
        cy_f = 2 * cy if cy_flag != 0 else cy
        cz_f = 2 * cz if cz_flag != 0 else cz

        s0 = wp.float64(0.0)
        s1 = wp.float64(0.0)
        s2 = wp.float64(0.0)

        for ox in range(dx_lo, dx_hi + 1):
            fx = cx_f + ox
            if fx < 0 or fx >= nfx:
                continue
            wx = wp.float64(1.0) if ox == 0 else wp.float64(0.5)
            for oy in range(dy_lo, dy_hi + 1):
                fy = cy_f + oy
                if fy < 0 or fy >= nfy:
                    continue
                wxy = wx * (wp.float64(1.0) if oy == 0 else wp.float64(0.5))
                for oz in range(dz_lo, dz_hi + 1):
                    fz = cz_f + oz
                    if fz < 0 or fz >= nfz:
                        continue
                    w = wxy * (wp.float64(1.0) if oz == 0 else wp.float64(0.5))
                    fbase = 3 * (fx * fyz + fy * nfz + fz)
                    s0 += w * r_f[fbase + 0]
                    s1 += w * r_f[fbase + 1]
                    s2 += w * r_f[fbase + 2]

        r_c[cbase + 0] = s0
        r_c[cbase + 1] = s1
        r_c[cbase + 2] = s2

    @wp.kernel
    def _gmg_h8_matvec_elem_kernel(
        u_flat: wp.array(dtype=wp.float64),
        e_elem: wp.array(dtype=wp.float64),
        ke_flat: wp.array(dtype=wp.float64),
        edofs_flat: wp.array(dtype=wp.int32),
        out_flat: wp.array(dtype=wp.float64),
    ):
        """Matrix-free H8 element-by-element matvec (FP64, legacy atomic scatter).

        Retained for backward compatibility; prefer ``_gmg_h8_matvec_gather_kernel``
        (atomic-free, zero-``edofs`` node-centric gather) for Phase W1+ / GPU execution.
        """
        e = wp.tid()
        ee = e_elem[e]
        ebase = 24 * e
        for i in range(24):
            acc = wp.float64(0.0)
            row_base = 24 * i
            for j in range(24):
                acc += ke_flat[row_base + j] * u_flat[edofs_flat[ebase + j]]
            dof_i = edofs_flat[ebase + i]
            wp.atomic_add(out_flat, dof_i, ee * acc)

    @wp.kernel
    def _gmg_h8_matvec_gather_kernel(
        u_flat: wp.array(dtype=wp.float64),
        e_elem: wp.array(dtype=wp.float64),
        ke_flat: wp.array(dtype=wp.float64),
        out_flat: wp.array(dtype=wp.float64),
        nx: wp.int32,
        ny: wp.int32,
        nz: wp.int32,
    ):
        """Atomic-free, zero-``edofs`` node-centric H8 elasticity matvec (FP64).

        One thread per grid node ``tid`` gathers contributions from up to 8 adjacent
        H8 elements using implicit ``(i, j, k)`` indexing (deterministic summation,
        zero global stiffness ``K``, zero ``edofs`` array, zero ``wp.atomic_add``).
        """
        tid = wp.tid()
        nny = ny + 1
        nnz = nz + 1
        nyz = nny * nnz
        ix = tid // nyz
        rem = tid - ix * nyz
        iy = rem // nnz
        iz = rem - iy * nnz

        y0 = wp.float64(0.0)
        y1 = wp.float64(0.0)
        y2 = wp.float64(0.0)

        for lx in range(2):
            ex = ix - lx
            if ex < 0 or ex >= nx:
                continue
            for ly in range(2):
                ey = iy - ly
                if ey < 0 or ey >= ny:
                    continue
                for lz in range(2):
                    ez = iz - lz
                    if ez < 0 or ez >= nz:
                        continue
                    ee = e_elem[ex * (ny * nz) + ey * nz + ez]
                    a_self = 4 * lx + 2 * ly + lz
                    r0 = 3 * a_self
                    rb0 = 24 * r0
                    rb1 = rb0 + 24
                    rb2 = rb0 + 48
                    loc0 = wp.float64(0.0)
                    loc1 = wp.float64(0.0)
                    loc2 = wp.float64(0.0)
                    for jx in range(2):
                        nx_nb = ex + jx
                        for jy in range(2):
                            ny_nb = ey + jy
                            for jz in range(2):
                                nz_nb = ez + jz
                                b_loc = 4 * jx + 2 * jy + jz
                                c0 = 3 * b_loc
                                nb_dof = 3 * (nx_nb * nyz + ny_nb * nnz + nz_nb)
                                u0 = u_flat[nb_dof + 0]
                                u1 = u_flat[nb_dof + 1]
                                u2 = u_flat[nb_dof + 2]
                                loc0 += (
                                    ke_flat[rb0 + c0 + 0] * u0
                                    + ke_flat[rb0 + c0 + 1] * u1
                                    + ke_flat[rb0 + c0 + 2] * u2
                                )
                                loc1 += (
                                    ke_flat[rb1 + c0 + 0] * u0
                                    + ke_flat[rb1 + c0 + 1] * u1
                                    + ke_flat[rb1 + c0 + 2] * u2
                                )
                                loc2 += (
                                    ke_flat[rb2 + c0 + 0] * u0
                                    + ke_flat[rb2 + c0 + 1] * u1
                                    + ke_flat[rb2 + c0 + 2] * u2
                                )
                    y0 += ee * loc0
                    y1 += ee * loc1
                    y2 += ee * loc2

        out_base = 3 * tid
        out_flat[out_base + 0] = y0
        out_flat[out_base + 1] = y1
        out_flat[out_base + 2] = y2

    @wp.kernel
    def _gmg_csr_matvec_kernel(
        indptr: wp.array(dtype=wp.int32),
        indices: wp.array(dtype=wp.int32),
        data: wp.array(dtype=wp.float64),
        x: wp.array(dtype=wp.float64),
        y: wp.array(dtype=wp.float64),
    ):
        """Device-resident FP64 CSR matvec ``y = A x`` for Level 1+ Galerkin operators."""
        row = wp.tid()
        start = indptr[row]
        end = indptr[row + 1]
        acc = wp.float64(0.0)
        for k in range(start, end):
            acc += data[k] * x[indices[k]]
        y[row] = acc

    @wp.kernel
    def _gmg_scale_mask_kernel(
        x_in: wp.array(dtype=wp.float64),
        phi_flat: wp.array(dtype=wp.float64),
        active_mask: wp.array(dtype=wp.int32),
        x_out: wp.array(dtype=wp.float64),
        use_phi: wp.int32,
    ):
        """Apply optional ``+ITD`` ``phi_flat`` scaling and zero inactive DOFs on device."""
        i = wp.tid()
        if active_mask[i] != 0:
            if use_phi != 0:
                x_out[i] = x_in[i] * phi_flat[i]
            else:
                x_out[i] = x_in[i]
        else:
            x_out[i] = wp.float64(0.0)

    @wp.kernel
    def _gmg_residual_mask_kernel(
        b_in: wp.array(dtype=wp.float64),
        au_in: wp.array(dtype=wp.float64),
        active_mask: wp.array(dtype=wp.int32),
        r_out: wp.array(dtype=wp.float64),
    ):
        """Compute masked residual ``r = b - A u`` on device (0.0 on inactive DOFs)."""
        i = wp.tid()
        if active_mask[i] != 0:
            r_out[i] = b_in[i] - au_in[i]
        else:
            r_out[i] = wp.float64(0.0)

    @wp.kernel
    def _gmg_axpy_mask_kernel(
        y_io: wp.array(dtype=wp.float64),
        x_in: wp.array(dtype=wp.float64),
        active_mask: wp.array(dtype=wp.int32),
        alpha: wp.float64,
    ):
        """In-place masked AXPY ``y <- y + alpha * x`` on device (0.0 on inactive DOFs)."""
        i = wp.tid()
        if active_mask[i] != 0:
            y_io[i] = y_io[i] + alpha * x_in[i]
        else:
            y_io[i] = wp.float64(0.0)

    @wp.kernel
    def _gmg_prolong_add_3d_kernel(
        u_c: wp.array(dtype=wp.float64),
        u_f_io: wp.array(dtype=wp.float64),
        active_f: wp.array(dtype=wp.int32),
        ncx: wp.int32,
        ncy: wp.int32,
        ncz: wp.int32,
        nfx: wp.int32,
        nfy: wp.int32,
        nfz: wp.int32,
        cx_flag: wp.int32,
        cy_flag: wp.int32,
        cz_flag: wp.int32,
    ):
        """In-place masked 3D separable trilinear prolongation ``u_f <- u_f + P u_c`` (atomic-free)."""
        tid = wp.tid()
        fyz = nfy * nfz
        ix = tid // fyz
        rem = tid - ix * fyz
        iy = rem // nfz
        iz = rem - iy * nfz

        if cx_flag != 0:
            ix0 = ix // 2
            ix1 = ix0 + (ix - 2 * ix0)
            wx1 = wp.float64(0.5) * wp.float64(ix - 2 * ix0)
        else:
            ix0 = ix
            ix1 = ix
            wx1 = wp.float64(0.0)
        wx0 = wp.float64(1.0) - wx1

        if cy_flag != 0:
            iy0 = iy // 2
            iy1 = iy0 + (iy - 2 * iy0)
            wy1 = wp.float64(0.5) * wp.float64(iy - 2 * iy0)
        else:
            iy0 = iy
            iy1 = iy
            wy1 = wp.float64(0.0)
        wy0 = wp.float64(1.0) - wy1

        if cz_flag != 0:
            iz0 = iz // 2
            iz1 = iz0 + (iz - 2 * iz0)
            wz1 = wp.float64(0.5) * wp.float64(iz - 2 * iz0)
        else:
            iz0 = iz
            iz1 = iz
            wz1 = wp.float64(0.0)
        wz0 = wp.float64(1.0) - wz1

        if ix1 >= ncx:
            ix1 = ncx - 1
        if iy1 >= ncy:
            iy1 = ncy - 1
        if iz1 >= ncz:
            iz1 = ncz - 1

        cyz = ncy * ncz
        fbase = 3 * tid
        for comp in range(3):
            if active_f[fbase + comp] == 0:
                u_f_io[fbase + comp] = wp.float64(0.0)
                continue
            v = wp.float64(0.0)
            v += (wx0 * wy0 * wz0) * u_c[3 * (ix0 * cyz + iy0 * ncz + iz0) + comp]
            if cz_flag != 0 and iz1 != iz0:
                v += (wx0 * wy0 * wz1) * u_c[3 * (ix0 * cyz + iy0 * ncz + iz1) + comp]
            if cy_flag != 0 and iy1 != iy0:
                v += (wx0 * wy1 * wz0) * u_c[3 * (ix0 * cyz + iy1 * ncz + iz0) + comp]
                if cz_flag != 0 and iz1 != iz0:
                    v += (wx0 * wy1 * wz1) * u_c[3 * (ix0 * cyz + iy1 * ncz + iz1) + comp]
            if cx_flag != 0 and ix1 != ix0:
                v += (wx1 * wy0 * wz0) * u_c[3 * (ix1 * cyz + iy0 * ncz + iz0) + comp]
                if cz_flag != 0 and iz1 != iz0:
                    v += (wx1 * wy0 * wz1) * u_c[3 * (ix1 * cyz + iy0 * ncz + iz1) + comp]
                if cy_flag != 0 and iy1 != iy0:
                    v += (wx1 * wy1 * wz0) * u_c[3 * (ix1 * cyz + iy1 * ncz + iz0) + comp]
                    if cz_flag != 0 and iz1 != iz0:
                        v += (wx1 * wy1 * wz1) * u_c[3 * (ix1 * cyz + iy1 * ncz + iz1) + comp]
            u_f_io[fbase + comp] = u_f_io[fbase + comp] + v


def damped_block_jacobi_step_warp(
    u: np.ndarray,
    r: np.ndarray,
    b_inv: np.ndarray,
    active_mask: np.ndarray,
    omega: float,
    device: str = "cpu",
) -> np.ndarray:
    """Execute one damped 3x3 Block-Jacobi step on Warp CPU/CUDA (falls back to NumPy).

    Args:
        u: Current displacement vector ``(3 * n_nodes,)`` in FP64.
        r: Residual vector ``(3 * n_nodes,)`` in FP64.
        b_inv: Inverse 3x3 nodal stiffness blocks ``(n_nodes, 3, 3)`` in FP64.
        active_mask: Boolean active-DOF mask ``(3 * n_nodes,)``.
        omega: Damping factor in ``(0, 2 / lambda_max)``.
        device: Warp target device (``"cpu"`` or ``"cuda:0"``).
    """
    u_arr = np.ascontiguousarray(u, dtype=np.float64).ravel()
    r_arr = np.ascontiguousarray(r, dtype=np.float64).ravel()
    bi_arr = np.ascontiguousarray(b_inv, dtype=np.float64)
    act_arr = np.ascontiguousarray(active_mask, dtype=bool).ravel()
    n_nodes = bi_arr.shape[0]
    if not HAS_WARP:
        z = np.einsum("nij,nj->ni", bi_arr, r_arr.reshape(n_nodes, 3)).ravel()
        out = u_arr + float(omega) * z
        out[~act_arr] = 0.0
        return out

    dev = ensure_warp_initialized(device)
    wp_u = wp.array(u_arr, dtype=wp.float64, device=dev)
    wp_r = wp.array(r_arr, dtype=wp.float64, device=dev)
    wp_bi = wp.array(bi_arr.ravel(), dtype=wp.float64, device=dev)
    wp_act = wp.array(act_arr.astype(np.int32), dtype=wp.int32, device=dev)
    wp_out = wp.zeros(u_arr.size, dtype=wp.float64, device=dev)
    wp.launch(
        _gmg_damped_block_jacobi_kernel,
        dim=n_nodes,
        inputs=[wp_u, wp_r, wp_bi, wp_act, wp_out, float(omega)],
        device=dev,
    )
    return wp_out.numpy()


def prolong_3d_warp(
    u_c: np.ndarray,
    coarsen_axes: tuple[bool, bool, bool],
    device: str = "cpu",
) -> np.ndarray:
    """Apply exact 3D separable trilinear prolongation on Warp CPU/CUDA (falls back to NumPy)."""
    arr_c = np.ascontiguousarray(u_c, dtype=np.float64)
    if arr_c.ndim != 4 or arr_c.shape[3] != 3:
        raise ValueError(f"Expected 4D vector field (nx, ny, nz, 3), got shape {arr_c.shape}.")
    ncx, ncy, ncz, _ = arr_c.shape
    cx_f, cy_f, cz_f = (bool(coarsen_axes[0]), bool(coarsen_axes[1]), bool(coarsen_axes[2]))
    nfx = (2 * ncx - 1) if cx_f else ncx
    nfy = (2 * ncy - 1) if cy_f else ncy
    nfz = (2 * ncz - 1) if cz_f else ncz
    if not HAS_WARP:
        from wht_hto.solvers.gmg_preconditioner import prolong_3d_numpy

        return prolong_3d_numpy(arr_c, (cx_f, cy_f, cz_f))

    dev = ensure_warp_initialized(device)
    wp_uc = wp.array(arr_c.ravel(), dtype=wp.float64, device=dev)
    wp_uf = wp.zeros(nfx * nfy * nfz * 3, dtype=wp.float64, device=dev)
    wp.launch(
        _gmg_prolong_3d_kernel,
        dim=nfx * nfy * nfz,
        inputs=[
            wp_uc, wp_uf,
            ncx, ncy, ncz,
            nfx, nfy, nfz,
            int(cx_f), int(cy_f), int(cz_f),
        ],
        device=dev,
    )
    return wp_uf.numpy().reshape(nfx, nfy, nfz, 3)


def restrict_3d_warp(
    r_f: np.ndarray,
    coarsen_axes: tuple[bool, bool, bool],
    device: str = "cpu",
) -> np.ndarray:
    """Apply exact adjoint restriction ``R = P^T`` on Warp CPU/CUDA (falls back to NumPy)."""
    arr_f = np.ascontiguousarray(r_f, dtype=np.float64)
    if arr_f.ndim != 4 or arr_f.shape[3] != 3:
        raise ValueError(f"Expected 4D vector field (nx, ny, nz, 3), got shape {arr_f.shape}.")
    nfx, nfy, nfz, _ = arr_f.shape
    cx_f, cy_f, cz_f = (bool(coarsen_axes[0]), bool(coarsen_axes[1]), bool(coarsen_axes[2]))
    if cx_f and nfx % 2 != 1:
        raise ValueError(f"Coarsened X axis requires odd fine node count, got {nfx}.")
    if cy_f and nfy % 2 != 1:
        raise ValueError(f"Coarsened Y axis requires odd fine node count, got {nfy}.")
    if cz_f and nfz % 2 != 1:
        raise ValueError(f"Coarsened Z axis requires odd fine node count, got {nfz}.")
    ncx = (nfx + 1) // 2 if cx_f else nfx
    ncy = (nfy + 1) // 2 if cy_f else nfy
    ncz = (nfz + 1) // 2 if cz_f else nfz
    if not HAS_WARP:
        from wht_hto.solvers.gmg_preconditioner import restrict_3d_numpy

        return restrict_3d_numpy(arr_f, (cx_f, cy_f, cz_f))

    dev = ensure_warp_initialized(device)
    wp_rf = wp.array(arr_f.ravel(), dtype=wp.float64, device=dev)
    wp_rc = wp.zeros(ncx * ncy * ncz * 3, dtype=wp.float64, device=dev)
    wp.launch(
        _gmg_restrict_3d_kernel,
        dim=ncx * ncy * ncz,
        inputs=[
            wp_rf, wp_rc,
            ncx, ncy, ncz,
            nfx, nfy, nfz,
            int(cx_f), int(cy_f), int(cz_f),
        ],
        device=dev,
    )
    return wp_rc.numpy().reshape(ncx, ncy, ncz, 3)


def h8_matvec_warp(
    u_flat: np.ndarray,
    e_elem: np.ndarray,
    ke_h8_24: np.ndarray,
    edofs_h8: np.ndarray,
    n_dof: int,
    device: str = "cpu",
) -> np.ndarray:
    """Apply matrix-free H8 elasticity matvec on Warp CPU/CUDA (falls back to NumPy)."""
    u_arr = np.ascontiguousarray(u_flat, dtype=np.float64).ravel()
    e_arr = np.ascontiguousarray(e_elem, dtype=np.float64).ravel()
    ke_arr = np.ascontiguousarray(ke_h8_24, dtype=np.float64)
    ed_arr = np.ascontiguousarray(edofs_h8, dtype=np.int32)
    if not HAS_WARP:
        ue = u_arr[ed_arr]
        fe = (ue @ ke_arr.T) * e_arr[:, None]
        return np.bincount(ed_arr.ravel(), weights=fe.ravel(), minlength=int(n_dof))

    dev = ensure_warp_initialized(device)
    wp_u = wp.array(u_arr, dtype=wp.float64, device=dev)
    wp_e = wp.array(e_arr, dtype=wp.float64, device=dev)
    wp_ke = wp.array(ke_arr.ravel(), dtype=wp.float64, device=dev)
    wp_ed = wp.array(ed_arr.ravel(), dtype=wp.int32, device=dev)
    wp_out = wp.zeros(int(n_dof), dtype=wp.float64, device=dev)
    wp.launch(
        _gmg_h8_matvec_elem_kernel,
        dim=int(e_arr.size),
        inputs=[wp_u, wp_e, wp_ke, wp_ed, wp_out],
        device=dev,
    )
    return wp_out.numpy()


def h8_matvec_gather_warp(
    u_flat: np.ndarray,
    e_elem: np.ndarray,
    ke_h8_24: np.ndarray,
    nx: int,
    ny: int,
    nz: int,
    device: str = "cpu",
) -> np.ndarray:
    """Apply atomic-free, zero-``edofs`` node-centric H8 matvec on Warp CPU/CUDA.

    Falls back to an equivalent implicit-indexing NumPy loop when ``warp-lang`` is
    not installed. Zero ``edofs`` array and zero ``wp.atomic_add`` calls.

    Args:
        u_flat: Global nodal displacement vector ``(3 * (nx+1)*(ny+1)*(nz+1),)`` in FP64.
        e_elem: Element stiffness field ``(nx * ny * nz,)`` or ``(nx, ny, nz)`` in FP64.
        ke_h8_24: Unit 24x24 H8 stiffness matrix in FP64.
        nx: Element count along X.
        ny: Element count along Y.
        nz: Element count along Z.
        device: Warp target device (``"cpu"`` or ``"cuda:0"``).
    """
    nx_i, ny_i, nz_i = int(nx), int(ny), int(nz)
    nny, nnz = ny_i + 1, nz_i + 1
    n_nodes = (nx_i + 1) * nny * nnz
    u_arr = np.ascontiguousarray(u_flat, dtype=np.float64).ravel()
    e_arr = np.ascontiguousarray(e_elem, dtype=np.float64).ravel()
    ke_arr = np.ascontiguousarray(ke_h8_24, dtype=np.float64).reshape(24, 24)
    if u_arr.size != 3 * n_nodes:
        raise ValueError(f"Expected u_flat size {3 * n_nodes}, got {u_arr.size}.")
    if e_arr.size != nx_i * ny_i * nz_i:
        raise ValueError(f"Expected e_elem size {nx_i * ny_i * nz_i}, got {e_arr.size}.")

    if not HAS_WARP:
        u4 = u_arr.reshape(nx_i + 1, nny, nnz, 3)
        e3 = e_arr.reshape(nx_i, ny_i, nz_i)
        out4 = np.zeros_like(u4)
        ue = np.empty((nx_i, ny_i, nz_i, 24), dtype=np.float64)
        for lx in range(2):
            for ly in range(2):
                for lz in range(2):
                    a = 4 * lx + 2 * ly + lz
                    ue[:, :, :, 3 * a : 3 * a + 3] = u4[lx : lx + nx_i, ly : ly + ny_i, lz : lz + nz_i, :]
        fe = (ue @ ke_arr.T) * e3[:, :, :, None]
        for lx in range(2):
            for ly in range(2):
                for lz in range(2):
                    a = 4 * lx + 2 * ly + lz
                    out4[lx : lx + nx_i, ly : ly + ny_i, lz : lz + nz_i, :] += fe[:, :, :, 3 * a : 3 * a + 3]
        return out4.ravel()

    dev = ensure_warp_initialized(device)
    wp_u = wp.array(u_arr, dtype=wp.float64, device=dev)
    wp_e = wp.array(e_arr, dtype=wp.float64, device=dev)
    wp_ke = wp.array(ke_arr.ravel(), dtype=wp.float64, device=dev)
    wp_out = wp.zeros(3 * n_nodes, dtype=wp.float64, device=dev)
    wp.launch(
        _gmg_h8_matvec_gather_kernel,
        dim=n_nodes,
        inputs=[wp_u, wp_e, wp_ke, wp_out, nx_i, ny_i, nz_i],
        device=dev,
    )
    return wp_out.numpy()
