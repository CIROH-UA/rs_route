module muskingcunge_module

    use precis
    implicit none

contains

subroutine muskingcungenwm(dt, qup, quc, qdp, ql, dx, bw, tw, twcc,&
    n, ncc, cs, s0, velp, depthp, qdc, velc, depthc, ck, cn, X, calculate_courant)

    !* exactly follows SUBMUSKINGCUNGE in NWM:
    !* 1) qup and quc for a reach in upstream limit take zero values all the time
    !* 2) initial value of depth of time t of each reach is equal to the value at time t-1
    !* 3) qup as well as quc at time t for a downstream reach in a serial network takes
    !*    exactly the same value qdp at time t (or qdc at time t-1) for the upstream reach

    implicit none

    real(prec), intent(in) :: dt
    real(prec), intent(in) :: qup, quc, qdp, ql
    real(prec), intent(in) :: dx, bw, tw, twcc, n, ncc, cs, s0
    real(prec), intent(in) :: velp
    real(prec), intent(in) :: depthp
    real(prec), intent(out) :: qdc, velc, depthc
    real(prec), intent(out) :: ck, cn, X
    logical, intent(in) :: calculate_courant
    real(prec) :: z
    real(prec) :: bfd, C1, C2, C3, C4

    !Uncomment next line for old initialization
    !real(prec) :: WPC, AREAC

    integer :: iter
    integer :: maxiter, tries
    logical :: converged, stalled
    real(prec) :: qref, h_seed, h_low, h_last, qmc
    logical :: collapsed
    real(prec) :: mindepth, aerror, rerror
    real(prec) :: R, twl, h_1, h, h_0, Qj, Qj_0

    ! qdc = 0.0
    ! velc = velp
    ! depthc = depthp

    !* parameters of Secant method
    maxiter  = 100
    mindepth = 0.01_prec

    aerror = 0.01_prec
    rerror = 1.0_prec
    tries = 0

    if(cs .eq. 0.0_prec) then
        z = 1.0_prec
    else
        z = 1.0_prec/cs          !channel side distance (m)
    endif

    if(bw .gt. tw) then   !effectively infinite deep bankful
        bfd = bw/0.00001_prec
    elseif (bw .eq. tw) then
        bfd =  bw/(2.0_prec*z)  !bankfull depth is effectively
    else
        bfd =  (tw - bw)/(2.0_prec*z)  !bankfull depth (m)
    endif

    !print *, bfd
    if (n .le. 0.0_prec .or. s0 .le. 0.0_prec .or. z .le. 0.0_prec .or. bw .le. 0.0_prec) then
        !print*, "Error in channel coefficients -> Muskingum cunge", n, s0, z, bw
        !call hydro_stop("In MUSKINGCUNGE() - Error in channel coefficients")
    end if

    !* Restart depths for a collapsed search, computed only when one collapses.
    qref = max(qup, quc, qdp, ql)
    h_seed = 0.0_prec
    h_low  = 0.0_prec
    h_last = 0.0_prec

    depthc = max(depthp, 0.0_prec)
    h     = (depthc * 1.33_prec) + mindepth !1.50 of  depthc
    h_0   = (depthc * 0.67_prec)            !0.50 of depthc

    !* Decide from the inputs only. qdc is intent(out): its value on entry is
    !* undefined (the bind(c) caller passes 0.0; a Fortran caller may pass the
    !* previous call's result, or nothing at all once the compiler drops the store).
    if(ql .gt. 0.0_prec .or. qup .gt. 0.0_prec .or. quc .gt. 0.0_prec &
        .or. qdp .gt. 0.0_prec) then  !only solve if there's water to flux
110 continue

        !* Qj_0 = 0 is the reference's (MUSKINGCUNGE.f90 label 110), lost in the
        !* port; interval 1 forms X from it on the first pass. The rest are here
        !* so every intent(inout) actual is defined before its first use.
        stalled = .false.
        Qj_0 = 0.0_prec
        Qj   = 0.0_prec
        C1   = 0.0_prec
        C2   = 0.0_prec
        C3   = 0.0_prec
        C4   = 0.0_prec

        !Uncomment next two lines for old initialization
        !WPC = 0.0_prec
        !AREAC = 0.0_prec

        iter = 0

        do while (rerror .gt. 0.01_prec .and. aerror .ge. mindepth .and. iter .le. maxiter)

            !Uncomment next four lines for old initialization
            !call secant2_h(z, bw, bfd, twcc, s0, n, ncc, dt, dx, &
            !    qdp, ql, qup, quc, h_0, 1, WPC, Qj_0, C1, C2, C3, C4)
            !call secant2_h(z, bw, bfd, twcc, s0, n, ncc, dt, dx, &
            !    qdp, ql, qup, quc, h, 2, WPC, Qj, C1, C2, C3, C4)

            !Uncomment next four lines for new initialization
            call secant2_h(z, bw, bfd, twcc, s0, n, ncc, dt, dx, &
                qdp, ql, qup, quc, h_0, 1, Qj_0, C1, C2, C3, C4, X)
            call secant2_h(z, bw, bfd, twcc, s0, n, ncc, dt, dx, &
                qdp, ql, qup, quc, h, 2, Qj, C1, C2, C3, C4, X)

            !* Neither branch may set h_1 = h: a zero step reads as convergence
            !* below, which publishes the iterate as if it were a root.
            if(Qj_0-Qj .ne. 0.0_prec) then
                h_1 = h - ((Qj * (h_0 - h))/(Qj_0 - Qj)) !update h, 3rd estimate

                !* Negative step means the root is below the bracket, so halve
                !* towards zero; expanding h upwards moved away from it.
                if(h_1 .lt. 0.0_prec) then
                    h_1 = 0.5_prec * h
                endif
            else
                h_1 = h            !* degenerate slope; repeating it reproduces it
                stalled = .true.
            endif

            if(h .gt. 0.0_prec) then
                rerror = abs((h_1 - h)/h) !relative error is new estimate and 2nd estimate
                aerror = abs(h_1 -h)      !absolute error
            else
                rerror = 0.0_prec
                aerror = 0.9_prec
            endif

            h_0  = max(0.0_prec,h)
            h    = max(0.0_prec,h_1)
            iter = iter + 1
                        !write(41,"(3i5,2x,8f15.4)") k, i, iter, dmy1, Qj_0, dmy2, Qj, h_0, h, rerror, aerror
                        !write(42,*) k, i, iter, dmy1, Qj_0, dmy2, Qj, h_0, h, rerror, aerror
            if( h .lt. mindepth) then  ! exit loop if depth is very small
                goto 111
            endif
            if( stalled ) then
                goto 111
            endif
        end do !*do while (rerror .gt. 0.01 .and. ....
111    continue

        !* Seeded near zero depth the search settles on the equation's degenerate
        !* root (celerity about zero, C3 = 1), where the segment passes its own
        !* previous outflow whatever arrives. The step tests accept that root; the
        !* residual does not, since at a root the Muskingum estimate and the Manning
        !* flow agree. Restart from wide-rectangle normal depths, widest section
        !* first. A repeat landing is a steep root, not a collapse, only if the
        !* Manning flow there carries at least half the estimate.
        qmc = (C1*qup) + (C2*quc) + (C3*qdp) + C4
        collapsed = (qref .gt. 0.0_prec) .and. (abs(Qj) .gt. 0.1_prec * abs(qmc)) .and. &
                    (abs(Qj) .gt. 0.01_prec)
        if (h_last .gt. 0.0_prec .and. abs(h - h_last) .le. 0.05_prec * max(h, mindepth) &
            .and. Qj .le. 0.5_prec * abs(qmc)) then
            collapsed = .false.
        endif
        if (collapsed .and. tries .le. 4) then
            tries = tries + 1
            h_last = h
            if (h_seed .eq. 0.0_prec) then
                h_seed = (qref * n / (bw * sqrt(s0)))**0.6_prec
                h_low  = (qref * n / (max(twcc, tw, bw) * sqrt(s0)))**0.6_prec
            endif
            select case (tries)
            case (1)
                h = h_low
            case (2)
                h = sqrt(h_low * h_seed)
            case (3)
                h = h_seed
            case default
                h = 4.0_prec * h_seed
            end select
            h_0   = h * 0.67_prec
            h     = h * 1.33_prec
            maxiter = maxiter + 25
            aerror = 0.01_prec
            rerror = 1.0_prec
            goto 110
        endif

        !* iter alone is not failure: the loop can meet its tolerance on the
        !* same pass that takes iter to maxiter. A stall is never convergence.
        converged = (.not. stalled) .and. &
            ((rerror .le. 0.01_prec) .or. (aerror .lt. mindepth))

        if(.not. converged .and. (stalled .or. iter .ge. maxiter)) then
            tries = tries + 1

            if(tries .le. 4) then  ! expand the search space
                h     =  h * 1.33_prec
                h_0   =  h_0 * 0.67_prec
                maxiter = maxiter + 25 !and increase the number of allowable iterations
                !* Restart the error measures with the search. Left at the values the
                !* failed pass ended on (rerror = aerror = 0 after a stall), they can
                !* already meet the loop test, so the loop body is skipped and the
                !* expanded guess is published with the C1..C4 just zeroed at label 110.
                rerror = 1.0_prec
                aerror = 0.01_prec
                goto 110
            endif

            !* Search abandoned. Publishing h returns it as next step's depthp,
            !* re-seeding the same failing search, so hold the previous depth.
            !* Both intervals, in order: interval 2 forms X from interval 1's C1..C4.
            h = max(depthp, mindepth)
            call secant2_h(z, bw, bfd, twcc, s0, n, ncc, dt, dx, &
                qdp, ql, qup, quc, h, 1, Qj_0, C1, C2, C3, C4, X)
            call secant2_h(z, bw, bfd, twcc, s0, n, ncc, dt, dx, &
                qdp, ql, qup, quc, h, 2, Qj, C1, C2, C3, C4, X)
                    !print*, "Musk Cunge WARNING: Failure to converge"
                    !print*, 'RouteLink index:', idx + linkls_s(my_id+1) - 1
                    !print*, "id,err,iters,tries",PC*ncc))/(WP+WPC))) * &
                    !        (AREA+AREAC) * (R**(2./3.)) * sqrt(s0)) idx, rerror, iter, tries
                    !print*, "Ck,X,dt,Km",Ck,X,dt,Km
                    !print*, "s0,dx,h",s0,dx,h
                    !print*, "qup,quc,qdp,ql", qup,quc,qdp,ql
                    !print*, "bfd,bw,tw,twl", bfd,bw,tw,twl
                    !print*, "Qmc,Qmn", (C1*qup)+(C2*quc)+(C3*qdp) + C4,((1/(((WP*n)+(WPC*ncc))/(WP+WPC))) * &
                    !        (AREA+AREAC) * (R**(2./3.)) * sqrt(s0))
        endif

        !*yw added for test
        !*DY and LKR Added to update for channel loss
        if(((C1*qup)+(C2*quc)+(C3*qdp) + C4) .lt. 0.0_prec) then
            if( (C4 .lt. 0.0_prec) .and. (abs(C4) .gt. (C1*qup)+(C2*quc)+(C3*qdp)) )  then ! channel loss greater than water in chan
                qdc = 0.0_prec
                !qdc = -111.1
            else
                qdc = MAX( ( (C1*qup)+(C2*quc) + C4),((C1*qup)+(C3*qdp) + C4) )
                !qdc = -222.2
            endif
        else
            qdc = ((C1*qup)+(C2*quc)+(C3*qdp) + C4) !-- pg 295 Bedient huber
            !write(*,*)"C1", C1, "qup", qup, "C2", C2, "quc", quc, "C3", C3, "qdp", qdp, "C4", C4
            !qdc = -333.3
        endif

        call hydraulic_geometry(h, bfd, bw, twcc, z, twl, R)
        !TODO: The following line allows the system to reproduce the current
        !velocity calculation, however the hydraulic radius provided is not
        !taking into account the flood-plan flow, nor is the velocity
        !accouting for the variation in Manning n.
        R = (h*(bw + twl) / 2.0_prec) / (bw + 2.0_prec*(((twl - bw) / 2.0_prec)**2.0_prec + h**2.0_prec)**0.5_prec)
        velc = (1.0_prec/n) * (R **(2.0_prec/3.0_prec)) * sqrt(s0)  !*average velocity in m/s
        depthc = h
    else   !*no flow to route
        qdc = 0.0_prec
        cn = 0.0_prec
        ck = 0.0_prec
        !qdc = -444.4
        velc = 0.0_prec
        depthc = 0.0_prec
    end if !*if(ql .gt. 0.0 .or. ...

    ! *************************************************************
    ! call courant subroutine here
    ! *************************************************************
    if (calculate_courant) then
        call courant(h, bfd, bw, twcc, ncc, s0, n, z, dx, dt, ck, cn)
    end if
    !print*, "deep down", depthc

end subroutine muskingcungenwm

!**---------------------------------------------------**!
!*                                                     *!
!*                 SECANT2 SUBROUTINE                  *!
!*                                                     *!
!**---------------------------------------------------**!
!Uncomment this function signature for old initialization
!subroutine secant2_h(z, bw, bfd, twcc, s0, n, ncc, dt, dx, &
!    qdp, ql, qup, quc, h, interval, WPC, Qj, C1, C2, C3, C4)

!Uncomment this function signature for new initialization
subroutine secant2_h(z, bw, bfd, twcc, s0, n, ncc, dt, dx, &
    qdp, ql, qup, quc, h, interval, Qj, C1, C2, C3, C4, X)

    implicit none

    real(prec), intent(in) :: z, bw, bfd, twcc, s0, n, ncc
    real(prec), intent(in) :: dt, dx
    real(prec), intent(in) :: qdp, ql, qup, quc
    real(prec), intent(in) :: h
    !* NOT intent(out): interval 1 reads Qj, and interval 2 reads C1..C4, before
    !* assigning them. Declaring them intent(out) let the compiler treat the
    !* caller's stores as dead and delete them, so the reads picked up whatever
    !* the stack held and the published depth depended on call order.
    real(prec), intent(inout) :: Qj, C1, C2, C3, C4
    real(prec), intent(out) :: X
    integer,    intent(in) :: interval

    real(prec) :: twl, AREA, WP, R
    real(prec) :: Ck, Cn, Km, D
    integer    :: upper_interval, lower_interval

    !Uncomment for old initialization
    !real(prec), intent(out) :: WPC
    !real(prec) :: AREAC
    !Uncomment for new initialization
    real(prec) :: WPC, AREAC

    twl = 0.0_prec
    WP = 0.0_prec

    !Uncomment next line for old initialization
    !AREA = 0.0_prec
    !Uncomment next two lines for new initialization
    WPC = 0.0_prec
    AREA = 0.0_prec
    AREAC = 0.0_prec

    R = 0.0_prec
    Ck = 0.0_prec
    Cn = 0.0_prec

    Km = 0.0_prec
    X = 0.0_prec
    D = 0.0_prec

    !--upper interval -----------
    upper_interval = 1
    !--lower interval -----------
    lower_interval = 2


    call hydraulic_geometry(h, bfd, bw, twcc, z, &
        twl, R, AREA, AREAC, WP, WPC)

    !**kinematic celerity, c
    if( (h .gt. bfd) .and. (twcc .gt. 0.0_prec) .and. (ncc .gt. 0.0_prec) ) then
    !*water outside of defined channel weight the celerity by the contributing area, and
    !*assume that the mannings of the spills is 2x the manning of the channel
        Ck = max(0.0_prec,((sqrt(s0)/n) &
            * ((5.0_prec/3.0_prec)*R**(2.0_prec/3.0_prec) &
            - ((2.0_prec/3.0_prec)*R**(5.0_prec/3.0_prec) &
            * (2.0_prec*sqrt(1.0_prec + z*z)/(bw+2.0_prec*bfd*z)))) &
            * AREA &
            + ((sqrt(s0)/(ncc))*(5.0_prec/3.0_prec) &
            * (h-bfd)**(2.0_prec/3.0_prec))*AREAC) &
            / (AREA+AREAC))
    else
        if(h .gt. 0.0_prec) then !avoid divide by zero
            Ck = max(0.0_prec,(sqrt(s0)/n) &
                * ((5.0_prec/3.0_prec)*R**(2.0_prec/3.0_prec) &
                - ((2.0_prec/3.0_prec)*R**(5.0_prec/3.0_prec) &
                * (2.0_prec*sqrt(1.0_prec + z*z)/(bw+2.0_prec*h*z)))))
        else
            Ck = 0.0_prec
        endif
    endif

    !**MC parameter, K
    if(Ck .gt. 0.0_prec) then
        Km = max(dt,dx/Ck)
    else
        Km = dt
    endif

    !**MC parameter, X
    if( (h .gt. bfd) .and. (twcc .gt. 0.0_prec) .and. (ncc .gt. 0.0_prec) .and. (Ck .gt. 0.0_prec) ) then !water outside of defined channel
        !H0
        if (interval .eq. upper_interval) then
            X = min(0.5_prec,max(0.0_prec,0.5_prec*(1.0_prec-(Qj/(2.0_prec*twcc*s0*Ck*dx)))))
        endif
        if (interval .eq. lower_interval) then
        !H
            X = min(0.5_prec,max(0.25_prec,0.5_prec*(1.0_prec-(((C1*qup)+(C2*quc)+(C3*qdp) + C4)/(2.0_prec*twcc*s0*Ck*dx)))))
        endif
    else
        if(Ck .gt. 0.0_prec) then
            !H0
            if (interval .eq. upper_interval) then
                X = min(0.5_prec,max(0.0_prec,0.5_prec*(1.0_prec-(Qj/(2.0_prec*twl*s0*Ck*dx)))))
            endif
            !H
            if (interval .eq. lower_interval) then
                X = min(0.5_prec,max(0.25_prec,0.5_prec*(1.0_prec-(((C1*qup)+(C2*quc)+(C3*qdp) + C4)/(2.0_prec*twl*s0*Ck*dx)))))
            endif
        else
            X = 0.5_prec
        endif
    endif

    !write(45,"(3i5,2x,4f10.3)") gk, gi, idx, h, Ck, Km, X
    D = (Km*(1.0_prec - X) + dt/2.0_prec)              !--seconds
    if(D .eq. 0.0_prec) then
        !print *, "FATAL ERROR: D is 0 in MUSKINGCUNGE", Km, X, dt,D
        !call hydro_stop("In MUSKINGCUNGE() - D is 0.")
    endif

    C1 =  (Km*X + dt/2.0_prec)/D
    C2 =  (dt/2.0_prec - Km*X)/D
    C3 =  (Km*(1.0_prec-X)-dt/2.0_prec)/D
    C4 =  (ql*dt)/D

    !H
    if (interval .eq. lower_interval) then
        if( (C4 .lt. 0.0_prec) .and. (abs(C4) .gt. (C1*qup)+(C2*quc)+(C3*qdp)))  then
            C4 = -((C1*qup)+(C2*quc)+(C3*qdp))
        endif
    endif
    !!Uncomment to show WP/WPC behavior above bankfull
    !if (interval .eq. upper_interval) then
    !    print *,"secant1 --", "WP:", WP, "WPC:", WPC
    !else
    !    print *,"secant2 --", "WP:", WP, "WPC:", WPC
    !endif

    if((WP+WPC) .gt. 0.0_prec) then  !avoid divide by zero
        Qj =  ((C1*qup)+(C2*quc)+(C3*qdp) + C4) - ((1.0_prec/(((WP*n)+(WPC*ncc))/(WP+WPC))) * &
                (AREA+AREAC) * (R**(2.0_prec/3.0_prec)) * sqrt(s0)) !f(x)
    else
        Qj = 0.0_prec
    endif

end subroutine secant2_h


!**---------------------------------------------------**!
!*                                                     *!
!*                 COURANT SUBROUTINE                  *!
!*                                                     *!
!**---------------------------------------------------**!
subroutine courant(h, bfd, bw, twcc, ncc, s0, n, z, dx, dt, ck, cn)

    implicit none

    real(prec), intent(in) :: h, bfd, bw, twcc, z
    real(prec), intent(in) :: ncc, s0, n, dx, dt
    real(prec), intent(out) :: ck
    real(prec), intent(out) :: cn
    real(prec) :: h_gt_bf, h_lt_bf, AREA, AREAC, WP, WPC, R
    real(prec) :: twl !UNUSED -- needed only for hydraulic_geometry call

    call hydraulic_geometry(h, bfd, bw, twcc, z, &
        twl, R, AREA, AREAC, WP, WPC, h_lt_bf, h_gt_bf)

    !* At h = 0 the area-weighted mean below is 0/0; MAX(0, NaN) is
    !* processor dependent (gfortran returns 0, others may return NaN).
    if ((AREA + AREAC) .gt. 0.0_prec) then
        ck = max(0.0_prec,((sqrt(s0)/n) &
            * ((5.0_prec/3.0_prec)*R**(2.0_prec/3.0_prec) &
            - ((2.0_prec/3.0_prec)*R**(5.0_prec/3.0_prec) &
            * (2.0_prec*sqrt(1.0_prec + z*z)/(bw+2.0_prec*h_lt_bf*z)))) &
            * AREA &
            + ((sqrt(s0)/(ncc))*(5.0_prec/3.0_prec) &
            * (h_gt_bf)**(2.0_prec/3.0_prec))*AREAC) &
            / (AREA+AREAC))
    else
        ck = 0.0_prec
    endif

    cn = ck * (dt/dx)

end subroutine courant

!**---------------------------------------------------**!
!*                                                     *!
!*           Hydraulic Geometry SUBROUTINE             *!
!*                                                     *!
!**---------------------------------------------------**!
subroutine hydraulic_geometry(h, bfd, bw, twcc, z, &
    twl, R, AREA, AREAC, WP, WPC, h_lt_bf, h_gt_bf)

    implicit none

    real(prec), intent(in) :: h, bfd, bw, twcc, z
    real(prec), intent(out), optional :: twl, R, AREA, AREAC, WP, WPC
    real(prec) :: twl_loc, R_loc, AREA_loc, AREAC_loc, WP_loc, WPC_loc
    real(prec), intent(out), optional :: h_gt_bf, h_lt_bf
    real(prec) :: h_gt_bf_loc, h_lt_bf_loc

    twl_loc = 0.0_prec
    R_loc = 0.0_prec
    AREA_loc = 0.0_prec
    AREAC_loc = 0.0_prec
    WP_loc = 0.0_prec
    WPC_loc = 0.0_prec

    twl_loc = bw + 2.0_prec*z*h

    h_gt_bf_loc = max(h - bfd, 0.0_prec)
    h_lt_bf_loc = min(bfd, h)
    
    ! Exception for NWM 3.0 channel geometry:
    ! if depth is beyond bankfull, but the floodplain width is zero,
    ! then just extend the trapezoidal channel upwards beyond bankfull
    if ( (h_gt_bf_loc .gt. 0.0_prec) .and. (twcc .le. 0.0_prec) ) then
        h_gt_bf_loc = 0.0_prec
        h_lt_bf_loc = h
    endif

    AREA_loc = (bw + h_lt_bf_loc * z ) * h_lt_bf_loc

    WP_loc = (bw + 2 * h_lt_bf_loc * sqrt(1 + z*z))

    AREAC_loc = (twcc * h_gt_bf_loc)

    if(h_gt_bf_loc .gt. 0.0_prec) then
        WPC_loc = twcc + (2 * (h_gt_bf_loc))
    else
        WPC_loc = 0
    endif

    R_loc   = (AREA_loc + AREAC_loc)/(WP_loc + WPC_loc)
    !R = (h*(bw + twl) / 2.0_prec) / (bw + 2.0_prec*(((twl - bw) / 2.0_prec)**2.0_prec + h**2.0_prec)**0.5_prec)
    if (present(twl)) then
        twl = twl_loc
    endif
    if (present(R)) then
        R = R_loc
    endif
    if (present(AREA)) then
        AREA = AREA_loc
    endif
    if (present(AREAC)) then
        AREAC = AREAC_loc
    endif
    if (present(WP)) then
        WP = WP_loc
    endif
    if (present(WPC)) then
        WPC = WPC_loc
    endif
    if (present(h_gt_bf)) then
        h_gt_bf = h_gt_bf_loc
    endif
    if (present(h_lt_bf)) then
        h_lt_bf = h_lt_bf_loc
    endif

end subroutine hydraulic_geometry


end module muskingcunge_module
