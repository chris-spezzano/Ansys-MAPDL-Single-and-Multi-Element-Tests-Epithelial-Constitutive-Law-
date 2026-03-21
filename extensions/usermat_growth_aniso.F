*deck,usermatps    USERDISTRIB  parallel                                gal
      subroutine usermatps (
     &                   matId, elemId,kDomIntPt, kLayer, kSectPt,
     &                   ldstep,isubst,keycut,
     &                   nDirect,nShear,ncomp,nStatev,nProp,
     &                   Time,dTime,Temp,dTemp,
     &                   stress,ustatev,dsdePl,sedEl,sedPl,epseq,
     &                   Strain,dStrain, epsPl, prop, coords,
     &                   var0, defGrad_t, defGrad,
     &                   tsstif, epsZZ,
     &                   cutFactor,
     &                   var1, var2, var3, var4, var5, var6, var7)
c
c --- Epithelial Tissue Model v4 (Anisotropic Growth) — Rodriguez extension
c
c     Extends usermat_growth.F (v3) with an ANISOTROPIC growth tensor.
c     Adds prop(10) = G_inf_y (growth stretch in Y direction).
c
c     Physics overview:
c       G(t) = diag( g_x(t), g_y(t) )           (anisotropic, planar 2D)
c       g_x(t) = 1 + (G_inf_x - 1) * (1 - exp(-t / tau_G))
c       g_y(t) = 1 + (G_inf_y - 1) * (1 - exp(-t / tau_G))
c
c     The elastic deformation gradient:
c       Fe = F * G^{-1}
c       Fe(1,1) = F(1,1)/g_x,  Fe(1,2) = F(1,2)/g_y
c       Fe(2,1) = F(2,1)/g_x,  Fe(2,2) = F(2,2)/g_y
c
c     When G_inf_y = G_inf_x (or nProp < 10 / prop(10) = 0), this
c     reduces exactly to the isotropic v3 model.  Full backward compatibility.
c
c     When G_inf_y = 1.0 and G_inf_x > 1.0, growth is purely uniaxial
c     along X — the intended test case for substrate-adhesion BCs.
c
c     Props layout (v4):
c       prop(1)  = K_mod        : area elasticity modulus
c       prop(2)  = A0           : reference area (stress-free target)
c       prop(3)  = gamma0       : cortical junction tension
c       prop(4)  = Lambda0      : isotropic contractility / active tension
c       prop(5)  = kappa0       : perimeter stiffness  (0 = disable)
c       prop(6)  = D_r          : rotational diffusivity  (0 = elastic)
c       prop(7)  = lambda_decay : wound-healing spatial decay length
c       prop(8)  = G_inf_x      : long-time growth stretch in X  (default 1.0)
c       prop(9)  = tau_G        : growth time constant  (default 1.0)
c       prop(10) = G_inf_y      : long-time growth stretch in Y  (default = G_inf_x)
c
c     State variables layout (v4, identical to v3):
c       ustatev(1) = M11  ]  Cell shape tensor M
c       ustatev(2) = M12  }
c       ustatev(3) = M22  ]
c       ustatev(4) = g_x  ]  Current anisotropic growth stretch components
c       ustatev(5) = 0    }  G_12 = 0 always
c       ustatev(6) = g_y  ]
c
c     Compilation:
c       Use extensions/compile_aniso.py to splice this deck into the full
c       usermat.F source, replacing *deck,usermatps.  The original usermat.F
c       is left untouched.
c
c --- -----------------------------------------------------------------
#include "impcom.inc"
c
      INTEGER matId, elemId, kDomIntPt, kLayer, kSectPt,
     &        ldstep,isubst,keycut,
     &        nDirect,nShear,ncomp,nStatev,nProp
      DOUBLE PRECISION Time, dTime, Temp, dTemp,
     &                 sedEl, sedPl, epseq, epsZZ, cutFactor
      DOUBLE PRECISION stress(ncomp), ustatev(nStatev),
     &                 dsdePl(ncomp,ncomp),
     &                 Strain(ncomp), dStrain(ncomp),
     &                 epsPl(ncomp), prop(nProp), coords(3),
     &                 defGrad(3,3), defGrad_t(3,3), tsstif(2)
      DOUBLE PRECISION var0, var1, var2, var3, var4, var5, var6, var7

c --- Local: base model ---
      INTEGER i, j
      DOUBLE PRECISION K_mod, A0, gamma0, Lambda0
      DOUBLE PRECISION F11, F12, F21, F22, J_det
      DOUBLE PRECISION B11, B22, B12, TrB
      DOUBLE PRECISION p_bulk, gJ, sig0_ref

c --- Local: extended model (v2) ---
      DOUBLE PRECISION kappa0, D_r, lambda_decay
      DOUBLE PRECISION M11, M12, M22
      DOUBLE PRECISION Mn11, Mn12, Mn22
      DOUBLE PRECISION Ft11, Ft12, Ft21, Ft22, Jt
      DOUBLE PRECISION dF11, dF12, dF21, dF22
      DOUBLE PRECISION Ldt11, Ldt12, Ldt21, Ldt22
      DOUBLE PRECISION adv11, adv12, adv22, relax_fac
      DOUBLE PRECISION gJ2
      DOUBLE PRECISION r_wound, Lambda_local

c --- Local: anisotropic Rodriguez growth (v4) ---
      DOUBLE PRECISION G_inf_x, G_inf_y, tau_G
      DOUBLE PRECISION g_x, g_y, inv_gx, inv_gy
      DOUBLE PRECISION Fe11, Fe12, Fe21, Fe22

c ============================================================
c  1.  Extract base material parameters
c ============================================================
      K_mod   = prop(1)
      A0      = prop(2)
      gamma0  = prop(3)
      Lambda0 = prop(4)

c ============================================================
c  2.  Extended parameters (v2) — default 0 when not supplied
c ============================================================
      kappa0       = 0.0d0
      D_r          = 0.0d0
      lambda_decay = 0.0d0
      if (nProp .ge. 5) kappa0       = prop(5)
      if (nProp .ge. 6) D_r          = prop(6)
      if (nProp .ge. 7) lambda_decay = prop(7)

c ============================================================
c  2b. Anisotropic Rodriguez growth parameters (v4)
c      Defaults: G_inf_x=1, tau_G=1 (no growth), G_inf_y=G_inf_x.
c      When nProp < 8: all defaults apply  → backward compat with v1/v2.
c      When nProp = 9: isotropic growth (G_inf_y = G_inf_x, same as v3).
c      When nProp >= 10 and prop(10) > 0: anisotropic growth activated.
c ============================================================
      G_inf_x = 1.0d0
      tau_G   = 1.0d0
      if (nProp .ge. 8) G_inf_x = prop(8)
      if (nProp .ge. 9) tau_G   = prop(9)

c     G_inf_y defaults to G_inf_x (isotropic) unless explicitly set
      G_inf_y = G_inf_x
      if (nProp .ge. 10) then
        if (prop(10) .gt. 0.0d0) G_inf_y = prop(10)
      end if

c ============================================================
c  3.  Control flags
c ============================================================
      keycut    = 0
      cutFactor = 0.0d0

c ============================================================
c  4.  Total deformation gradient components
c      (M-evolution in section 6 uses TOTAL F/Ft)
c ============================================================
      F11 = defGrad(1,1)
      F12 = defGrad(1,2)
      F21 = defGrad(2,1)
      F22 = defGrad(2,2)

c ============================================================
c  4b. Anisotropic Rodriguez multiplicative split:
c        F = Fe * G,  G = diag(g_x, g_y)
c
c      Growth laws (shared tau_G, independent long-time stretches):
c        g_x(t) = 1 + (G_inf_x - 1) * (1 - exp(-t / tau_G))
c        g_y(t) = 1 + (G_inf_y - 1) * (1 - exp(-t / tau_G))
c
c      Elastic deformation gradient (Fe = F * G^{-1}):
c        Fe(i,j=1) = F(i,1) / g_x   (X-column divided by g_x)
c        Fe(i,j=2) = F(i,2) / g_y   (Y-column divided by g_y)
c
c      When G_inf_x = G_inf_y: g_x = g_y = g, Fe = F/g (isotropic v3).
c ============================================================
      if (tau_G .le. 1.0d-10) tau_G = 1.0d-10

      g_x = 1.0d0 + (G_inf_x - 1.0d0)*(1.0d0 - exp(-Time / tau_G))
      g_y = 1.0d0 + (G_inf_y - 1.0d0)*(1.0d0 - exp(-Time / tau_G))

      if (g_x .le. 1.0d-10) g_x = 1.0d-10
      if (g_y .le. 1.0d-10) g_y = 1.0d-10

      inv_gx = 1.0d0 / g_x
      inv_gy = 1.0d0 / g_y

c     Fe = F * G^{-1}:   column j=1 scaled by 1/g_x, column j=2 by 1/g_y
      Fe11 = F11 * inv_gx
      Fe12 = F12 * inv_gy
      Fe21 = F21 * inv_gx
      Fe22 = F22 * inv_gy

c ============================================================
c  5.  Kinematics: Je = det(Fe),  Be = Fe * Fe^T
c      All downstream stress/tangent code uses these elastic quantities.
c ============================================================
      J_det = Fe11*Fe22 - Fe12*Fe21
      if (J_det .le. 1.0d-8) J_det = 1.0d-8

      B11 = Fe11*Fe11 + Fe12*Fe12
      B22 = Fe21*Fe21 + Fe22*Fe22
      B12 = Fe11*Fe21 + Fe12*Fe22
      TrB = B11 + B22

c ============================================================
c  6.  Cell shape tensor M
c      Evolution uses TOTAL F/Ft (cell shape tracks physical motion).
c      When nStatev < 3 or D_r = 0: M falls back to Be.
c ============================================================
      if (nStatev .ge. 3 .and. D_r .gt. 0.0d0) then

c       6a.  Recover previous M (initialise to I on first call)
        M11 = ustatev(1)
        M12 = ustatev(2)
        M22 = ustatev(3)
        if (M11 .eq. 0.0d0 .and. M22 .eq. 0.0d0) then
          M11 = 1.0d0
          M12 = 0.0d0
          M22 = 1.0d0
        end if

c       6b.  Velocity-gradient increment using TOTAL F, Ft:
        Ft11 = defGrad_t(1,1)
        Ft12 = defGrad_t(1,2)
        Ft21 = defGrad_t(2,1)
        Ft22 = defGrad_t(2,2)
        Jt   = Ft11*Ft22 - Ft12*Ft21
        if (Jt .le. 1.0d-8) Jt = 1.0d-8

        dF11 = F11 - Ft11
        dF12 = F12 - Ft12
        dF21 = F21 - Ft21
        dF22 = F22 - Ft22

        Ldt11 = ( dF11*Ft22 - dF12*Ft21) / Jt
        Ldt12 = (-dF11*Ft12 + dF12*Ft11) / Jt
        Ldt21 = ( dF21*Ft22 - dF22*Ft21) / Jt
        Ldt22 = (-dF21*Ft12 + dF22*Ft11) / Jt

c       6c.  Symmetric advection
        adv11 = 2.0d0*Ldt11*M11 + Ldt12*M12 + M12*Ldt21
        adv22 = 2.0d0*Ldt22*M22 + Ldt21*M12 + M12*Ldt12
        adv12 = Ldt11*M12 + Ldt12*M22 + M11*Ldt21 + M12*Ldt22

c       6d.  Semi-implicit relaxation toward I
        relax_fac = 1.0d0 + 2.0d0*D_r*dTime
        Mn11 = (M11 + adv11 + 2.0d0*D_r*dTime) / relax_fac
        Mn22 = (M22 + adv22 + 2.0d0*D_r*dTime) / relax_fac
        Mn12 = (M12 + adv12               ) / relax_fac

c       6e.  Store updated M
        ustatev(1) = Mn11
        ustatev(2) = Mn12
        ustatev(3) = Mn22

      else
        Mn11 = B11
        Mn12 = B12
        Mn22 = B22
      end if

c ============================================================
c  6f. Store anisotropic growth stretches in statevars 4-6 (v4)
c      ustatev(4) = g_x,  ustatev(5) = 0 (no shear),  ustatev(6) = g_y
c ============================================================
      if (nStatev .ge. 6) then
        ustatev(4) = g_x
        ustatev(5) = 0.0d0
        ustatev(6) = g_y
      end if

c ============================================================
c  7.  Spatially-varying contractility (wound healing) — unchanged
c ============================================================
      if (lambda_decay .gt. 1.0d-10) then
        r_wound      = sqrt(coords(1)**2 + coords(2)**2)
        Lambda_local = Lambda0 * exp(-r_wound / lambda_decay)
      else
        Lambda_local = Lambda0
      end if

c ============================================================
c  8.  Kappa0 perimeter stiffness (uses Je)
c ============================================================
      gJ2 = kappa0 / (J_det * J_det)

c ============================================================
c  9.  Cauchy stress — uses elastic Be (B11/B22/B12) and Je (J_det)
c ============================================================
      p_bulk   = K_mod*(J_det - A0) + Lambda_local
      gJ       = gamma0 / J_det
      sig0_ref = gamma0

      stress(1) = p_bulk + gJ*Mn11 - sig0_ref + gJ2*(B11 - 0.5d0*TrB)
      stress(2) = p_bulk + gJ*Mn22 - sig0_ref + gJ2*(B22 - 0.5d0*TrB)
      stress(3) =          gJ*Mn12            + gJ2*B12

c ============================================================
c  10. Consistent tangent (dsdePl)
c      Correct for prescribed anisotropic growth (G depends on Time only,
c      not on the strain increment — tangent structure identical to v3).
c ============================================================
      do i = 1, ncomp
        do j = 1, ncomp
          dsdePl(j,i) = 0.0d0
        end do
      end do

      dsdePl(1,1) = K_mod*J_det + 2.0d0*gJ*Mn11
      dsdePl(2,2) = K_mod*J_det + 2.0d0*gJ*Mn22
      dsdePl(1,2) = K_mod*J_det
      dsdePl(2,1) = K_mod*J_det
      dsdePl(3,3) = gJ * (Mn11 + Mn22) * 0.5d0

      dsdePl(1,1) = dsdePl(1,1) + 2.0d0*gJ2*(2.0d0*B11 - 0.5d0*TrB)
      dsdePl(2,2) = dsdePl(2,2) + 2.0d0*gJ2*(2.0d0*B22 - 0.5d0*TrB)
      dsdePl(1,2) = dsdePl(1,2) - gJ2*TrB
      dsdePl(2,1) = dsdePl(2,1) - gJ2*TrB
      dsdePl(3,3) = dsdePl(3,3) + gJ2*TrB

c ============================================================
c  11. Transverse stiffness, out-of-plane, energies
c ============================================================
      tsstif(1) = gamma0
      tsstif(2) = gamma0
      epsZZ     = 0.0d0

      sedEl = 0.5d0 * K_mod * (J_det - A0)**2 +
     &        0.5d0 * gamma0 * TrB + Lambda_local * J_det
      sedPl = 0.0d0
      epseq = 0.0d0
      do i = 1, ncomp
        epsPl(i) = 0.0d0
      end do

      return
      end
