program test_ort_bridge
!---------------------------------------------------------------------------
! Standalone test for the Fortran -> C -> ONNX Runtime bridge used by the
! MMF NN emulator (mmf_onnx_inference.F90 + ort_c_bridge.c). Loads an ONNX
! model, runs a batch read from a text file, and compares against expected
! outputs produced by PyTorch (see make_test_model.py).
!
! Usage:
!   test_ort_bridge <model.onnx> <input.txt> <expected.txt> [cpu|cuda] [tol]
!
! The input/expected text files start with a header line "rows cols"
! followed by the matrix in row-major order (one row per sample).
!---------------------------------------------------------------------------
use mmf_onnx_inference, only : onnx_model, onnx_model_load, &
                               onnx_model_forward, onnx_model_release, &
                               onnx_errmsg_len
use, intrinsic :: iso_fortran_env, only : sp => real32

implicit none

type(onnx_model) :: model
character(len=1024) :: model_path, input_path, expected_path
character(len=16)   :: device_arg
character(len=32)   :: tol_arg
character(len=onnx_errmsg_len) :: errmsg
logical  :: use_cuda
real(sp) :: tol, max_diff, diff
real(sp), allocatable, target :: in_data(:,:)    ! (features, batch)
real(sp), allocatable, target :: out_data(:,:)   ! (features, batch)
real(sp), allocatable :: expected(:,:)           ! (features, batch)
integer  :: batch, in_features, out_features, exp_rows
integer  :: i, k, ierr, unit_in

call get_command_argument(1, model_path)
call get_command_argument(2, input_path)
call get_command_argument(3, expected_path)
device_arg = 'cpu'
call get_command_argument(4, device_arg)
tol_arg = ''
call get_command_argument(5, tol_arg)

if (len_trim(model_path) == 0 .or. len_trim(input_path) == 0 .or. &
    len_trim(expected_path) == 0) then
  print *, 'usage: test_ort_bridge <model.onnx> <input.txt> <expected.txt> [cpu|cuda] [tol]'
  stop 2
end if

use_cuda = (trim(device_arg) == 'cuda')
tol = 1.0e-3_sp
if (len_trim(tol_arg) > 0) read(tol_arg, *) tol

! ---- read input matrix (file is row-major [batch, features]) ----
open(newunit=unit_in, file=trim(input_path), status='old', action='read')
read(unit_in, *) batch, in_features
allocate(in_data(in_features, batch))
read(unit_in, *) ((in_data(k,i), k=1,in_features), i=1,batch)
close(unit_in)

! ---- read expected output matrix ----
open(newunit=unit_in, file=trim(expected_path), status='old', action='read')
read(unit_in, *) exp_rows, out_features
if (exp_rows /= batch) then
  print *, 'FAIL: input and expected batch sizes differ'
  stop 1
end if
allocate(expected(out_features, batch))
read(unit_in, *) ((expected(k,i), k=1,out_features), i=1,batch)
close(unit_in)

allocate(out_data(out_features, batch))
out_data = 0.0_sp

! ---- load model and run ----
print *, 'loading model: ', trim(model_path)
print *, 'device:        ', trim(device_arg)
call onnx_model_load(model, trim(model_path), use_cuda, 0, ierr, errmsg)
if (ierr /= 0) then
  print *, 'FAIL: onnx_model_load: ', trim(errmsg)
  stop 1
end if

call onnx_model_forward(model, in_data, out_data, ierr, errmsg)
if (ierr /= 0) then
  print *, 'FAIL: onnx_model_forward: ', trim(errmsg)
  stop 1
end if

! run a second time to make sure repeated inference on one session works
call onnx_model_forward(model, in_data, out_data, ierr, errmsg)
if (ierr /= 0) then
  print *, 'FAIL: onnx_model_forward (2nd call): ', trim(errmsg)
  stop 1
end if

! ---- compare ----
max_diff = 0.0_sp
do i = 1, batch
  do k = 1, out_features
    diff = abs(out_data(k,i) - expected(k,i))
    if (diff > max_diff) max_diff = diff
  end do
end do

print *, 'batch, in_features, out_features = ', batch, in_features, out_features
print *, 'max abs diff vs expected         = ', max_diff
print *, 'tolerance                        = ', tol

call onnx_model_release(model)

if (max_diff <= tol) then
  print *, 'PASS'
else
  print *, 'FAIL: max abs diff exceeds tolerance'
  stop 1
end if

end program test_ort_bridge
