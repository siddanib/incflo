#include <incflo.H>
#include <prob_bc.H>

using namespace amrex;

void incflo::fillphysbc_velocity (int lev, Real time, MultiFab& vel, int ng)
{
    PhysBCFunct<GpuBndryFuncFab<IncfloVelFill> > physbc(geom[lev], get_velocity_bcrec(),
                                                        IncfloVelFill{m_probtype, m_bc_velocity});
    physbc.FillBoundary(vel, 0, AMREX_SPACEDIM, IntVect(ng), time, 0);
}

void incflo::fillphysbc_density (int lev, Real time, MultiFab& density, int ng)
{
    PhysBCFunct<GpuBndryFuncFab<IncfloDenFill> > physbc(geom[lev],
                                                        get_density_bcrec(),
                                                        IncfloDenFill{m_probtype, m_bc_density, m_bc_velocity});
    physbc.FillBoundary(density, 0, 1, IntVect(ng), time, 0);
}

void incflo::fillphysbc_tracer (int lev, Real time, MultiFab& tracer, int ng)
{
    if (m_ntrac > 0) {
        PhysBCFunct<GpuBndryFuncFab<IncfloTracFill> > physbc
            (geom[lev], get_tracer_bcrec(), IncfloTracFill{m_probtype, m_ntrac, m_bc_tracer_d, m_bc_velocity});
        physbc.FillBoundary(tracer, 0, m_ntrac, IntVect(ng), time, 0);
    }
}

void incflo::fillphysbc_temperature (int lev, Real time, MultiFab& temperature, int ng)
{
    if (m_use_temperature)
    {
        PhysBCFunct<GpuBndryFuncFab<IncfloTempFill> > physbc
            (geom[lev], get_temperature_bcrec(),
             IncfloTempFill{m_probtype, m_bc_temperature, m_bc_velocity});
        physbc.FillBoundary(temperature, 0, 1, IntVect(ng), time, 0);
    }
}

// Coulomb wall-normal gradient factor: |du_T/dn| = coeff * |u_T| with
//   coeff = mu_f * max(p_h,0) / eta_wall / sqrt(|u_T|^2 + eps^2)
// Shared by the viscous BC (fill_coulomb_flux_ghost_cells) and the
// higher-order wall-face gradients (set_coulomb_wall_ho_gradients).
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real coulomb_wall_grad_coeff (Real mu_f, Real p_wall, Real eta_w, Real uT2, Real eps2) noexcept
{
    return (eta_w > Real(0.)) ? mu_f * p_wall / eta_w / std::sqrt(uT2 + eps2) : Real(0.);
}

// Fill ghost cells of vel with Coulomb friction flux values (∂u_T/∂n) for
// inhomogNeumann diffusion BC. Called immediately before setLevelBC for the
// diffusion tensor solve when coulomb_wall faces are present.
//
// Ghost cell convention (matches AMReX mllinop_apply_innu kernels):
//   lo face: bcval = +mu_f * max(p_h+p_cc,0) / eta_wall * (u_T / |u_T|)
//   hi face: bcval = -mu_f * max(p_h+p_cc,0) / eta_wall * (u_T / |u_T|)
// Normal direction ghost holds Dirichlet value: ghost = -interior (gives 0 at face).
void incflo::fill_coulomb_flux_ghost_cells (int lev,
                                             MultiFab& vel,
                                             MultiFab const& cc_eta)
{
    bool has_coulomb = false;
    for (int dir = 0; dir < AMREX_SPACEDIM && !has_coulomb; ++dir) {
        if (m_bc_type[Orientation(dir,Orientation::low )] == BC::coulomb_wall ||
            m_bc_type[Orientation(dir,Orientation::high)] == BC::coulomb_wall) {
            has_coulomb = true;
        }
    }
    if (!has_coulomb) return;

    MultiFab p_hydro(vel.boxArray(), vel.DistributionMap(), 1, 0,
                     MFInfo(), vel.Factory());
    compute_cc_hydrostatic_pressure_at_level(lev, &p_hydro,
                                             &m_leveldata[lev]->density,
                                             0.0, geom[lev], 0);

    Array<MultiFab,AMREX_SPACEDIM> eta_face = average_velocity_eta_to_faces(lev, cc_eta);

    // Resolve dynamic pressure to CC regardless of projection type.
    // p_cc is only allocated when m_use_cc_proj = true; the default nodal
    // projection path allocates p_nd instead, so we average it here.
    MultiFab p_dyn_local;
    MultiFab const* p_dyn = nullptr;
    if (m_use_cc_proj) {
        p_dyn = &m_leveldata[lev]->p_cc;
    } else {
        p_dyn_local.define(vel.boxArray(), vel.DistributionMap(), 1, 0,
                           MFInfo(), vel.Factory());
        amrex::average_node_to_cellcenter(p_dyn_local, 0,
                                          m_leveldata[lev]->p_nd, 0, 1);
        p_dyn = &p_dyn_local;
    }

    const Box& domain = Geom(lev).Domain();
    const Real eps2   = m_coulomb_eps * m_coulomb_eps;

    GpuArray<BC,   AMREX_SPACEDIM*2> bc_type = m_bc_type;
    GpuArray<Real, AMREX_SPACEDIM*2> bc_mu   = m_bc_mu_coulomb;

#ifdef _OPENMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
    for (MFIter mfi(vel, TilingIfNotGPU()); mfi.isValid(); ++mfi)
    {
        Box const& vbx = mfi.validbox();
        Array4<Real>       const& vel_a  = vel.array(mfi);
        Array4<Real const> const& pcc_a  = p_dyn->const_array(mfi);
        Array4<Real const> const& phyd_a = p_hydro.const_array(mfi);

        for (int dir = 0; dir < AMREX_SPACEDIM; ++dir)
        {
            Array4<Real const> const& eta_a = eta_face[dir].const_array(mfi);

            // --- lo face ---
            {
                Orientation ori(dir, Orientation::low);
                if (bc_type[ori] == BC::coulomb_wall &&
                    vbx.smallEnd(dir) == domain.smallEnd(dir))
                {
                    Real mu_f = bc_mu[ori];
                    Box gbx = amrex::adjCellLo(vbx, dir, 1);
                    ParallelFor(gbx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
                    {
                        int ii = i + (dir==0 ? 1 : 0);
                        int jj = j + (dir==1 ? 1 : 0);
                        int kk = k + (dir==2 ? 1 : 0);

                        // Considering only hydrostatic pressure
                        // Real p_wall = amrex::max(phyd_a(ii,jj,kk) + pcc_a(ii,jj,kk), Real(0.));
                        Real p_wall = amrex::max(phyd_a(ii,jj,kk), Real(0.));

                        Real uT2 = Real(0.);
                        AMREX_D_TERM(if (dir!=0) uT2 += vel_a(ii,jj,kk,0)*vel_a(ii,jj,kk,0);,
                                     if (dir!=1) uT2 += vel_a(ii,jj,kk,1)*vel_a(ii,jj,kk,1);,
                                     if (dir!=2) uT2 += vel_a(ii,jj,kk,2)*vel_a(ii,jj,kk,2););

                        // lo wall: face index == interior cell index
                        Real eta_w = eta_a(ii, jj, kk);
                        Real coeff = coulomb_wall_grad_coeff(mu_f, p_wall, eta_w, uT2, eps2);

                        AMREX_D_TERM(
                            vel_a(i,j,k,0) = (dir!=0) ?  coeff*vel_a(ii,jj,kk,0) : -vel_a(ii,jj,kk,0);,
                            vel_a(i,j,k,1) = (dir!=1) ?  coeff*vel_a(ii,jj,kk,1) : -vel_a(ii,jj,kk,1);,
                            vel_a(i,j,k,2) = (dir!=2) ?  coeff*vel_a(ii,jj,kk,2) : -vel_a(ii,jj,kk,2););
                    });
                }
            }

            // --- hi face ---
            {
                Orientation ori(dir, Orientation::high);
                if (bc_type[ori] == BC::coulomb_wall &&
                    vbx.bigEnd(dir) == domain.bigEnd(dir))
                {
                    Real mu_f = bc_mu[ori];
                    Box gbx = amrex::adjCellHi(vbx, dir, 1);
                    ParallelFor(gbx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
                    {
                        int ii = i - (dir==0 ? 1 : 0);
                        int jj = j - (dir==1 ? 1 : 0);
                        int kk = k - (dir==2 ? 1 : 0);

                        // Considering only hydrostatic pressure
                        // Real p_wall = amrex::max(phyd_a(ii,jj,kk) + pcc_a(ii,jj,kk), Real(0.));
                        Real p_wall = amrex::max(phyd_a(ii,jj,kk), Real(0.));

                        Real uT2 = Real(0.);
                        AMREX_D_TERM(if (dir!=0) uT2 += vel_a(ii,jj,kk,0)*vel_a(ii,jj,kk,0);,
                                     if (dir!=1) uT2 += vel_a(ii,jj,kk,1)*vel_a(ii,jj,kk,1);,
                                     if (dir!=2) uT2 += vel_a(ii,jj,kk,2)*vel_a(ii,jj,kk,2););

                        // hi wall: face index == ghost cell index
                        Real eta_w = eta_a(i, j, k);
                        Real coeff = -coulomb_wall_grad_coeff(mu_f, p_wall, eta_w, uT2, eps2);

                        AMREX_D_TERM(
                            vel_a(i,j,k,0) = (dir!=0) ? coeff*vel_a(ii,jj,kk,0) : -vel_a(ii,jj,kk,0);,
                            vel_a(i,j,k,1) = (dir!=1) ? coeff*vel_a(ii,jj,kk,1) : -vel_a(ii,jj,kk,1);,
                            vel_a(i,j,k,2) = (dir!=2) ? coeff*vel_a(ii,jj,kk,2) : -vel_a(ii,jj,kk,2););
                    });
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Higher-order granular stress on coulomb_wall faces.
//
// The explicit higher-order fluxes are built from MLTensorOp::compVelGrad. For
// a coulomb_wall the tangential velocity components are inhomogNeumann, which
// AMReX treats as Neumann in applyBC (ghost = interior), so compVelGrad returns
// d u_T / dn = 0 on the wall face; the Coulomb value only enters the viscous
// operator as a RHS term. This function overwrites, on every coulomb_wall face,
// the wall-normal derivative of each tangential component with the Coulomb
// value used by the viscous BC (same p_h, face eta, mu_f, eps and sign
// convention as fill_coulomb_flux_ghost_cells):
//   lo face: d u_t / d x_dir = +coeff * u_t,  hi face: -coeff * u_t,
// u_t taken in the first interior cell. All other gradient components are left
// as computed by compVelGrad. gradVel[dir] component order (3D):
//   dU/dx, dV/dx, dW/dx, dU/dy, dV/dy, dW/dy, dU/dz, dV/dz, dW/dz  -> dir*D + n
// ---------------------------------------------------------------------------
void incflo::set_coulomb_wall_ho_gradients (int lev,
                                            Array<MultiFab*,AMREX_SPACEDIM> const& gradVel,
                                            MultiFab const& vel,
                                            MultiFab const& cc_eta)
{
    bool has_coulomb = false;
    for (int dir = 0; dir < AMREX_SPACEDIM && !has_coulomb; ++dir) {
        if (m_bc_type[Orientation(dir,Orientation::low )] == BC::coulomb_wall ||
            m_bc_type[Orientation(dir,Orientation::high)] == BC::coulomb_wall) {
            has_coulomb = true;
        }
    }
    if (!has_coulomb) return;

    MultiFab p_hydro(vel.boxArray(), vel.DistributionMap(), 1, 0,
                     MFInfo(), vel.Factory());
    compute_cc_hydrostatic_pressure_at_level(lev, &p_hydro,
                                             &m_leveldata[lev]->density,
                                             0.0, geom[lev], 0);

    Array<MultiFab,AMREX_SPACEDIM> eta_face = average_velocity_eta_to_faces(lev, cc_eta);

    const Box& domain = Geom(lev).Domain();
    const Real eps2   = m_coulomb_eps * m_coulomb_eps;
    GpuArray<BC,   AMREX_SPACEDIM*2> bc_type = m_bc_type;
    GpuArray<Real, AMREX_SPACEDIM*2> bc_mu   = m_bc_mu_coulomb;

#ifdef _OPENMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
    for (MFIter mfi(vel); mfi.isValid(); ++mfi)
    {
        Box const& vbx = mfi.validbox();
        Array4<Real const> const& vel_a  = vel.const_array(mfi);
        Array4<Real const> const& phyd_a = p_hydro.const_array(mfi);

        for (int dir = 0; dir < AMREX_SPACEDIM; ++dir)
        {
            Array4<Real const> const& eta_a  = eta_face[dir].const_array(mfi);
            Array4<Real      > const& grad_a = gradVel[dir]->array(mfi);

            for (int side = 0; side < 2; ++side)
            {
                Orientation ori(dir, side == 0 ? Orientation::low : Orientation::high);
                const bool on_wall = (side == 0) ? (vbx.smallEnd(dir) == domain.smallEnd(dir))
                                                 : (vbx.bigEnd(dir)   == domain.bigEnd(dir));
                if (bc_type[ori] != BC::coulomb_wall || !on_wall) { continue; }
                const Real mu_f = bc_mu[ori];
                const Real sgn  = (side == 0) ? Real(1.) : Real(-1.);
                // boundary faces of this valid box (face-centred indices)
                Box fbx = (side == 0) ? amrex::bdryLo(vbx, dir) : amrex::bdryHi(vbx, dir);
                ParallelFor(fbx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
                {
                    // first interior cell: lo face index == cell index; hi face index - 1
                    int ii = i - ((side == 1 && dir == 0) ? 1 : 0);
                    int jj = j - ((side == 1 && dir == 1) ? 1 : 0);
                    int kk = k - ((side == 1 && dir == 2) ? 1 : 0);
                    Real p_wall = amrex::max(phyd_a(ii,jj,kk), Real(0.));
                    Real uT2 = Real(0.);
                    for (int n = 0; n < AMREX_SPACEDIM; ++n) {
                        if (n != dir) { uT2 += vel_a(ii,jj,kk,n)*vel_a(ii,jj,kk,n); }
                    }
                    Real coeff = sgn * coulomb_wall_grad_coeff(mu_f, p_wall, eta_a(i,j,k), uT2, eps2);
                    for (int n = 0; n < AMREX_SPACEDIM; ++n) {
                        if (n != dir) { grad_a(i,j,k,dir*AMREX_SPACEDIM + n) = coeff * vel_a(ii,jj,kk,n); }
                    }
                });
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Zero the tangential components of the higher-order flux on coulomb_wall faces
// (the Coulomb law, applied through the viscous BC, sets the total tangential
// traction on the wall face); the normal component is kept. fluxes[dir] has
// AMREX_SPACEDIM components = flux of momentum component n through dir-faces.
// incflo.ho_wall_diag = 1 prints, before zeroing, the largest |tangential| and
// |normal| higher-order flux on the coulomb_wall faces and the largest |normal|
// flux on the first interior faces.
//
// incflo.coulomb_wall_ho_tangential = zero (default) | transmit
//   zero:     as above; the Coulomb law sets the total tangential wall traction.
//   transmit: the tangential higher-order flux on the coulomb_wall face is kept
//             as computed from the face velocity gradients (wall-normal
//             derivative of u_T = Coulomb value, set_coulomb_wall_ho_gradients).
//             The Coulomb law then sets only the mu_1 (viscous) part of the
//             wall traction, and the mu_2/mu_3 normal-stress part
//             (e.g. A_yz ~ -(mu2 + 2 mu3) p u_y u_z / (u_y^2 + u_z^2) on a y-wall)
//             is carried by the wall, so the traction need not be collinear
//             with the slip.
// ---------------------------------------------------------------------------
void incflo::zero_coulomb_wall_ho_tangential_fluxes (int lev,
                                            Array<MultiFab*,AMREX_SPACEDIM> const& fluxes)
{
    const Box& domain = Geom(lev).Domain();
    int diag = 0;
    std::string ho_tan = "zero";
    {
        ParmParse pp("incflo");
        pp.query("ho_wall_diag", diag);
        pp.query("coulomb_wall_ho_tangential", ho_tan);
    }
    if (ho_tan != "zero" && ho_tan != "transmit") {
        amrex::Abort("incflo.coulomb_wall_ho_tangential must be 'zero' or 'transmit'");
    }
    const bool transmit = (ho_tan == "transmit");
    static bool announced = false;
    if (!announced) {
        amrex::Print() << "coulomb_wall faces: tangential higher-order flux "
                       << (transmit ? "TRANSMITTED (kept)" : "ZEROED") << "\n";
        announced = true;
    }

    for (int dir = 0; dir < AMREX_SPACEDIM; ++dir)
    {
        for (int side = 0; side < 2; ++side)
        {
            Orientation ori(dir, side == 0 ? Orientation::low : Orientation::high);
            if (m_bc_type[ori] != BC::coulomb_wall) { continue; }
            // face index of the boundary face and of the first interior face
            const int iwall = (side == 0) ? domain.smallEnd(dir) : domain.bigEnd(dir) + 1;
            const int iin   = (side == 0) ? iwall + 1 : iwall - 1;

            if (diag) {
                Real mx_tan = Real(0.), mx_nrm = Real(0.), mx_in = Real(0.);
                for (MFIter mfi(*fluxes[dir]); mfi.isValid(); ++mfi)
                {
                    Box const& fb = mfi.validbox();
                    Array4<Real const> const& f = fluxes[dir]->const_array(mfi);
                    const auto lo = amrex::lbound(fb);
                    const auto hi = amrex::ubound(fb);
                    for (int k = lo.z; k <= hi.z; ++k) {
                    for (int j = lo.y; j <= hi.y; ++j) {
                    for (int i = lo.x; i <= hi.x; ++i) {
                        const int idx = (dir == 0) ? i : (dir == 1) ? j : k;
                        if (idx == iwall) {
                            for (int n = 0; n < AMREX_SPACEDIM; ++n) {
                                if (n == dir) { mx_nrm = amrex::max(mx_nrm, std::abs(f(i,j,k,n))); }
                                else          { mx_tan = amrex::max(mx_tan, std::abs(f(i,j,k,n))); }
                            }
                        } else if (idx == iin) {
                            mx_in = amrex::max(mx_in, std::abs(f(i,j,k,dir)));
                        }
                    }}}
                }
                ParallelDescriptor::ReduceRealMax(mx_tan);
                ParallelDescriptor::ReduceRealMax(mx_nrm);
                ParallelDescriptor::ReduceRealMax(mx_in);
                amrex::Print() << "ho_wall_diag lev " << lev << " " << ori
                               << ": max |tangential ho flux| on wall face ("
                               << (transmit ? "transmitted" : "zeroed") << ") " << mx_tan
                               << ", max |normal ho flux| wall face " << mx_nrm
                               << ", first interior face " << mx_in << "\n";
            }

            if (transmit) { continue; }   // keep the face-evaluated tangential ho flux

#ifdef _OPENMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
            for (MFIter mfi(*fluxes[dir], TilingIfNotGPU()); mfi.isValid(); ++mfi)
            {
                Box const& fb = mfi.tilebox();
                Array4<Real> const& f = fluxes[dir]->array(mfi);
                ParallelFor(fb, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
                {
                    const int idx = (dir == 0) ? i : (dir == 1) ? j : k;
                    if (idx == iwall) {
                        for (int n = 0; n < AMREX_SPACEDIM; ++n) {
                            if (n != dir) { f(i,j,k,n) = Real(0.); }
                        }
                    }
                });
            }
        }
    }
}
