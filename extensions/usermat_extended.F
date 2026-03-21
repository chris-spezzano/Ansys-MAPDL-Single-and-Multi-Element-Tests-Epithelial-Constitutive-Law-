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
c --- Extended Epithelial Tissue Model (v2)
c
c     Backward compatible with v1 (base model):
c       When nProp=4 and nStatev=0 this subroutine is algebraically identical
c       to the original usermatps.
c
c     Extended props layout:
c       prop(1)  = K_mod        : area elasticity modulus
c       prop(2)  = A0           : reference area (stress-free target)
c       prop(3)  = gamma0       : cortical junction tension
c       prop(4)  = Lambda0      : isotropic contractility / active tension
c       prop(5)  = kappa0       : perimeter stiffness  (0 = disable)
c       prop(6)  = D_r          : rotational diffusivity for cell-shape relaxation
c                                 (0 = purely elastic, M=B always)
c       prop(7)  = lambda_decay : wound-healing spatial decay length
c                                 (0 = spatially uniform Lambda0)
c
c     State variables layout (nStatev must be >= 3 to activate):
c       ustatev(1) = M11  ]  Cell shape tensor M (symmetric 2x2).
c       ustatev(2) = M12  }  Initialised to Identity on first substep.
c       ustatev(3) = M22  ]  Evolves by push-forward advection + D_r relaxation.
c
c     Physics summary:
c       Cauchy stress:
c         sigma_ij = [K*(J-A0) + Lambda_local] * delta_ij
c                  + (gamma0/J) * M_ij      -- junction tension via shape tensor
c                  - gamma0 * delta_ij      -- reference-state pre-stress cancel
c                  + (kappa0/J^2)*(B_ij - TrB/2*delta_ij)  -- perimeter stiffness
c
c       M evolution (semi-implicit, each substep):
c         M_new = (M + Ldt*M + M*Ldt^T + 2*D_r*dTime*I) / (1 + 2*D_r*dTime)
c         where Ldt = (F_new - F_old)*inv(F_old)  (velocity-gradient increment)
c
c       Wound healing:
c         Lambda_local = Lambda0 * exp(-r/lambda_decay)
c         where r = sqrt(coords(1)^2 + coords(2)^2)
c
c     Tangent notes:
c       Base tangent is consistent.  kappa0 tangent is a linearised approximation
c       (positive-definite, correct order of magnitude).  N-R will converge with
c       a few extra iterations for large kappa0; reduce substep size if needed.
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

c --- Local: extended model ---
      DOUBLE PRECISION kappa0, D_r, lambda_decay
      DOUBLE PRECISION M11, M12, M22
      DOUBLE PRECISION Mn11, Mn12, Mn22
      DOUBLE PRECISION Ft11, Ft12, Ft21, Ft22, Jt
      DOUBLE PRECISION dF11, dF12, dF21, dF22
      DOUBLE PRECISION Ldt11, Ldt12, Ldt21, Ldt22
      DOUBLE PRECISION adv11, adv12, adv22, relax_fac
      DOUBLE PRECISION gJ2
      DOUBLE PRECISION r_wound, Lambda_local

c ============================================================
c  1.  Extract base material parameters
c ============================================================
      K_mod   = prop(1)
      A0      = prop(2)
      gamma0  = prop(3)
      Lambda0 = prop(4)

c ============================================================
c  2.  Extended parameters (default 0 when not supplied)
c ============================================================
      kappa0       = 0.0d0
      D_r          = 0.0d0
      lambda_decay = 0.0d0
      if (nProp .ge. 5) kappa0       = prop(5)
      if (nProp .ge. 6) D_r          = prop(6)
      if (nProp .ge. 7) lambda_decay = prop(7)

c ============================================================
c  3.  Control flags
c ============================================================
      keycut    = 0
      cutFactor = 0.0d0

c ============================================================
c  4.  Deformation gradient components
c ============================================================
      F11 = defGrad(1,1)
      F12 = defGrad(1,2)
      F21 = defGrad(2,1)
      F22 = defGrad(2,2)

c ============================================================
c  5.  Kinematics: J, B
c ============================================================
      J_det = F11*F22 - F12*F21
      if (J_det .le. 1.0d-8) J_det = 1.0d-8

      B11 = F11*F11 + F12*F12
      B22 = F21*F21 + F22*F22
      B12 = F11*F21 + F12*F22
      TrB = B11 + B22

c ============================================================
c  6.  Cell shape tensor M
c      Activated only when nStatev >= 3 and D_r > 0.
c      Otherwise M = B (elastic limit, identical to v1 base).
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

c       6b.  Velocity-gradient increment: Ldt = (F - Ft) * inv(Ft)
c            inv([[a,b],[c,d]]) = [[d,-b],[-c,a]] / det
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

c       6c.  Symmetric advection: adv = Ldt*M + M*Ldt^T
        adv11 = 2.0d0*Ldt11*M11 + Ldt12*M12 + M12*Ldt21
        adv22 = 2.0d0*Ldt22*M22 + Ldt21*M12 + M12*Ldt12
        adv12 = Ldt11*M12 + Ldt12*M22 + M11*Ldt21 + M12*Ldt22

c       6d.  Semi-implicit relaxation toward I (stable for large D_r*dTime)
c            M_new = (M + adv + 2*D_r*dt*I) / (1 + 2*D_r*dt)
        relax_fac = 1.0d0 + 2.0d0*D_r*dTime
        Mn11 = (M11 + adv11 + 2.0d0*D_r*dTime) / relax_fac
        Mn22 = (M22 + adv22 + 2.0d0*D_r*dTime) / relax_fac
        Mn12 = (M12 + adv12               ) / relax_fac

c       6e.  Store updated M in state variables
        ustatev(1) = Mn11
        ustatev(2) = Mn12
        ustatev(3) = Mn22

      else
c       No shape-tensor viscoelasticity: M reduces to B (base v1 behaviour)
        Mn11 = B11
        Mn12 = B12
        Mn22 = B22
      end if

c ============================================================
c  7.  Spatially-varying contractility (wound healing)
c      Lambda_local = Lambda0 * exp(-r / lambda_decay)
c      r measured from domain origin; set lambda_decay=0 for uniform Lambda0.
c ============================================================
      if (lambda_decay .gt. 1.0d-10) then
        r_wound      = sqrt(coords(1)**2 + coords(2)**2)
        Lambda_local = Lambda0 * exp(-r_wound / lambda_decay)
      else
        Lambda_local = Lambda0
      end if

c ============================================================
c  8.  Kappa0 perimeter setup (gJ2 = 0 when kappa0 = 0)
c ============================================================
      gJ2 = kappa0 / (J_det * J_det)

c ============================================================
c  9.  Cauchy stress
c      sigma = (K*(J-A0)+Lambda_local)*I + (gamma0/J)*M - gamma0*I
c            + (kappa0/J^2)*(B - TrB/2*I)
c ============================================================
      p_bulk   = K_mod*(J_det - A0) + Lambda_local
      gJ       = gamma0 / J_det
      sig0_ref = gamma0

      stress(1) = p_bulk + gJ*Mn11 - sig0_ref + gJ2*(B11 - 0.5d0*TrB)
      stress(2) = p_bulk + gJ*Mn22 - sig0_ref + gJ2*(B22 - 0.5d0*TrB)
      stress(3) =          gJ*Mn12            + gJ2*B12

c ============================================================
c  10. Consistent tangent (dsdePl)
c      Base tangent is exact.
c      Kappa0 tangent is a linearised approximation around the current
c      deformed state; positive-definite and O(kappa0) accurate.
c ============================================================
      do i = 1, ncomp
        do j = 1, ncomp
          dsdePl(j,i) = 0.0d0
        end do
      end do

c     Base tangent (using Mn — correct when D_r=0, approximate when D_r>0)
      dsdePl(1,1) = K_mod*J_det + 2.0d0*gJ*Mn11
      dsdePl(2,2) = K_mod*J_det + 2.0d0*gJ*Mn22
      dsdePl(1,2) = K_mod*J_det
      dsdePl(2,1) = K_mod*J_det
      dsdePl(3,3) = gJ * (Mn11 + Mn22) * 0.5d0

c     Kappa0 additive correction (vanishes when kappa0=0)
      dsdePl(1,1) = dsdePl(1,1) + 2.0d0*gJ2*(2.0d0*B11 - 0.5d0*TrB)
      dsdePl(2,2) = dsdePl(2,2) + 2.0d0*gJ2*(2.0d0*B22 - 0.5d0*TrB)
      dsdePl(1,2) = dsdePl(1,2) - gJ2*TrB
      dsdePl(2,1) = dsdePl(2,1) - gJ2*TrB
      dsdePl(3,3) = dsdePl(3,3) + gJ2*TrB

c ============================================================
c  11. Transverse shear stiffness, out-of-plane strain, energies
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
