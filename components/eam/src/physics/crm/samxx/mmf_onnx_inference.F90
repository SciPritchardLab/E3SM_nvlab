module mmf_onnx_inference
!---------------------------------------------------------------------------
! Fortran interface to ONNX Runtime for the MMF NN emulator.
!
! This module is a pure iso_c_binding wrapper around the small C shim in
! ort_c_bridge.c (Fortran -> C -> ONNX Runtime C API). It deliberately has
! no dependency on ONNX Runtime headers or Fortran modules from any ML
! library, so it compiles everywhere; the ONNX Runtime shared library is
! only needed at link/run time, and only when MMF_NN_EMULATOR is enabled.
!
! Layout convention: ONNX tensors are row-major. A Fortran array dimensioned
! (features, batch) is column-major with the feature index fastest, which is
! exactly a row-major [batch, features] buffer. Callers therefore pass
! in_data(n_features_in, batch) and out_data(n_features_out, batch).
!---------------------------------------------------------------------------

use, intrinsic :: iso_c_binding, only: c_ptr, c_null_ptr, c_null_char, &
                                       c_associated, c_loc, c_int,     &
                                       c_long_long, c_float, c_char

implicit none
private

public :: onnx_model, onnx_model_load, onnx_model_forward, onnx_model_release
public :: onnx_errmsg_len

integer, parameter :: onnx_errmsg_len = 512

type onnx_model
  type(c_ptr) :: handle = c_null_ptr
end type onnx_model

interface

  function ort_bridge_create(model_path, use_cuda, device_id, intra_threads, &
                             handle_out, errmsg, errmsg_len) result(rc)      &
                             bind(C, name='ort_bridge_create')
    import :: c_char, c_int, c_ptr
    character(kind=c_char), intent(in)  :: model_path(*)
    integer(c_int), value,  intent(in)  :: use_cuda
    integer(c_int), value,  intent(in)  :: device_id
    integer(c_int), value,  intent(in)  :: intra_threads
    type(c_ptr),            intent(out) :: handle_out
    character(kind=c_char), intent(out) :: errmsg(*)
    integer(c_int), value,  intent(in)  :: errmsg_len
    integer(c_int) :: rc
  end function ort_bridge_create

  function ort_bridge_run(handle, input, batch, in_features, output, &
                          out_features, errmsg, errmsg_len) result(rc) &
                          bind(C, name='ort_bridge_run')
    import :: c_char, c_int, c_long_long, c_ptr
    type(c_ptr), value,        intent(in)  :: handle
    type(c_ptr), value,        intent(in)  :: input
    integer(c_long_long), value, intent(in) :: batch
    integer(c_long_long), value, intent(in) :: in_features
    type(c_ptr), value,        intent(in)  :: output
    integer(c_long_long), value, intent(in) :: out_features
    character(kind=c_char),    intent(out) :: errmsg(*)
    integer(c_int), value,     intent(in)  :: errmsg_len
    integer(c_int) :: rc
  end function ort_bridge_run

  subroutine ort_bridge_destroy(handle) bind(C, name='ort_bridge_destroy')
    import :: c_ptr
    type(c_ptr), value, intent(in) :: handle
  end subroutine ort_bridge_destroy

end interface

contains

  !-------------------------------------------------------------------------
  ! Load an .onnx model and create an inference session.
  !   use_cuda  : .true. selects the CUDA execution provider (CPU fallback
  !               for unsupported ops), .false. runs CPU-only
  !   device_id : CUDA device ordinal; with srun GPU binding each MPI rank
  !               usually sees one visible device, so 0
  !-------------------------------------------------------------------------
  subroutine onnx_model_load(model, model_path, use_cuda, device_id, ierr, errmsg)
    type(onnx_model), intent(inout) :: model
    character(len=*), intent(in)    :: model_path
    logical,          intent(in)    :: use_cuda
    integer,          intent(in)    :: device_id
    integer,          intent(out)   :: ierr
    character(len=*), intent(out)   :: errmsg

    character(kind=c_char) :: c_path(len_trim(model_path)+1)
    character(kind=c_char) :: c_errmsg(onnx_errmsg_len)
    integer(c_int) :: c_use_cuda
    integer :: i, n

    call onnx_model_release(model)

    n = len_trim(model_path)
    do i = 1, n
      c_path(i) = model_path(i:i)
    end do
    c_path(n+1) = c_null_char

    c_use_cuda = 0
    if (use_cuda) c_use_cuda = 1

    ierr = ort_bridge_create(c_path, c_use_cuda, int(device_id, c_int), &
                             1_c_int, model%handle, c_errmsg,           &
                             int(onnx_errmsg_len, c_int))
    call c_to_f_string(c_errmsg, errmsg)
  end subroutine onnx_model_load

  !-------------------------------------------------------------------------
  ! Run inference on a batch.
  !   in_data (n_features_in,  batch) float32, host memory
  !   out_data(n_features_out, batch) float32, host memory, written in place
  !-------------------------------------------------------------------------
  subroutine onnx_model_forward(model, in_data, out_data, ierr, errmsg)
    type(onnx_model),              intent(in)    :: model
    real(c_float), target, contiguous, intent(in)    :: in_data(:,:)
    real(c_float), target, contiguous, intent(inout) :: out_data(:,:)
    integer,                       intent(out)   :: ierr
    character(len=*),              intent(out)   :: errmsg

    character(kind=c_char) :: c_errmsg(onnx_errmsg_len)
    integer(c_long_long) :: batch, in_features, out_features

    if (.not. c_associated(model%handle)) then
      ierr = 1
      errmsg = 'onnx_model_forward called before onnx_model_load'
      return
    end if

    in_features  = int(size(in_data,  1), c_long_long)
    out_features = int(size(out_data, 1), c_long_long)
    batch        = int(size(in_data,  2), c_long_long)

    if (int(size(out_data, 2), c_long_long) /= batch) then
      ierr = 1
      errmsg = 'onnx_model_forward: in_data and out_data batch sizes differ'
      return
    end if

    ierr = ort_bridge_run(model%handle, c_loc(in_data), batch, in_features, &
                          c_loc(out_data), out_features, c_errmsg,          &
                          int(onnx_errmsg_len, c_int))
    call c_to_f_string(c_errmsg, errmsg)
  end subroutine onnx_model_forward

  subroutine onnx_model_release(model)
    type(onnx_model), intent(inout) :: model
    if (c_associated(model%handle)) then
      call ort_bridge_destroy(model%handle)
      model%handle = c_null_ptr
    end if
  end subroutine onnx_model_release

  subroutine c_to_f_string(c_str, f_str)
    character(kind=c_char), intent(in)  :: c_str(:)
    character(len=*),       intent(out) :: f_str
    integer :: i
    f_str = ''
    do i = 1, min(size(c_str), len(f_str))
      if (c_str(i) == c_null_char) exit
      f_str(i:i) = c_str(i)
    end do
  end subroutine c_to_f_string

end module mmf_onnx_inference
