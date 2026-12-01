! Driver for fullkerr (github.com/andymummeryastro/fullkerr), used by
! validation/fullkerr_compare.py. Built against fullkerr.f90 with its
! `program wrapper` block removed (the compare script does this).
!
!   driver a incl M mdot_edd delta_j f1 f2 xi D_kpc
!
! Writes one line per bin on fullkerr's internal energy grid (300 log bins
! from 0.05 to 75 keV, so its rebinning is the identity):
! E_lo E_hi photar / D^2, in photons cm^-2 s^-1 per bin.
program driver
  implicit none
  integer, parameter :: ne = 300
  real ear(0:ne), photar(ne), param(8)
  double precision d_kpc
  integer i, ifl
  character(len=32) arg
  do i = 1, 8
    call get_command_argument(i, arg)
    read(arg, *) param(i)
  end do
  call get_command_argument(9, arg)
  read(arg, *) d_kpc
  do i = 0, ne
    ear(i) = 0.05 * (75.0 / 0.05)**(real(i) / real(ne))
  end do
  call fullkerr(ear, ne, param, ifl, photar)
  do i = 1, ne
    write(*, '(3es17.8)') ear(i-1), ear(i), photar(i) / d_kpc**2
  end do
end program driver
