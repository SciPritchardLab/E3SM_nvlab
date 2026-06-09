#!/usr/bin/env python3

# Launch an E3SM-NN hybrid job that couples the NN through ONNX Runtime
# (Fortran -> C -> ONNX Runtime C API), with GPU inference via the CUDA
# execution provider. This replaces example_job_submit_hybrid_ftorch_withcuda.py
# after the FTorch path broke with NERSC's PyTorch 2.6.0 upgrade; see
# setup_onnxruntime_on_perlmutter.md in this directory for the one-time
# onnxruntime install and background.
#
# Prerequisites:
#   - onnxruntime 1.14.1 GPU binaries unpacked somewhere shared (onnxruntime_path below)
#   - a cuDNN 8.x for CUDA 11 library directory (module or tarball; cudnn_lib_path below)
#   - an exported .onnx model (climsim-kaggle-edition/evaluation/online/export_onnx_wrapper.py)
#
# (The original python script template was provided by Walter Hannah, whannah1.)

#---------------------------------------------------------------------------------------------------
class clr:END,RED,GREEN,MAGENTA,CYAN = '\033[0m','\033[31m','\033[32m','\033[35m','\033[36m'
def run_cmd(cmd): print('\n'+clr.GREEN+cmd+clr.END) ; os.system(cmd); return
#---------------------------------------------------------------------------------------------------
import os, datetime, subprocess as sp, numpy as np
import shutil, glob
newcase,config,build,clean,submit,continue_run = False,False,False,False,False,False

acct = 'm4334'

case_prefix = 'example_job_submit_hybrid_onnx_withcuda'

top_dir  = os.getenv('HOME')
scratch_dir = os.getenv('SCRATCH')
case_dir = scratch_dir+'/e3sm_mlt_scratch/'
src_dir  = top_dir+'/nvidia_codes/E3SM_nvlab/'
user_cpp = '-DMMF_NN_EMULATOR' # NN hybrid test

# ONNX Runtime install prefix (contains include/ and lib/); needed at build time
onnxruntime_path = '/global/cfs/cdirs/m4334/shared/onnxruntime-linux-x64-gpu-1.14.1'
os.environ["ONNXRUNTIME_ROOT"] = onnxruntime_path
# Directory containing libcudnn.so.8 built for CUDA 11 (module path or tarball lib/);
# needed at run time by the CUDA execution provider. Find one via 'module avail cudnn'.
cudnn_lib_path = '/global/cfs/cdirs/m4334/shared/cudnn-linux-x86_64-8.9.7.29_cuda11-archive/lib'

# RESTART
runtype = 'branch' # startup, hybrid,  branch
refdate = '0002-12-30' # only works for branch (and hybrid?)
reftod = '00000' # or 21600, 43200, 64800
# clean        = True
newcase      = True
config       = True
build        = True
submit       = True
#continue_run = True
src_mod_atm  = False

debug_mode = False

dtime = 1200 # set to 0 to use a default value

#stop_opt,stop_n,resub,walltime = 'nmonths',1, 1, '00:30:00'
stop_opt,stop_n,resub,walltime = 'nmonths',13, 0,'00:30:00'
#stop_opt,stop_n,resub,walltime = 'ndays',10, 0,'00:30:00'

ne,npg=4,2;  num_nodes=2  ; grid=f'ne{ne}pg{npg}_ne{ne}pg{npg}'
# ne,npg=30,2; num_nodes=32 ; grid=f'ne{ne}pg{npg}_ne{ne}pg{npg}'

compset,arch   = 'F2010-MMF1','GNUGPU'

#queue = 'regular'
queue = 'debug'

case_list = [case_prefix, ]

if debug_mode: case_list.append('debug')

case='.'.join(case_list)
#---------------------------------------------------------------------------------------------------
# MMF_NN_EMULATOR
# Exported ONNX model (wrapper with normalization/constraints baked in);
# produced by climsim-kaggle-edition/evaluation/online/export_onnx_wrapper.py
f_torch_model = '/pscratch/sd/z/zeyuanhu/hugging/E3SM-MMF_ne4/saved_models_wrapper/v2rh_mc_fix_huber.onnx'

cb_spinup_step = 5
f_cb_strato_water_constraint = '.true.'

f_cb_do_ramp = '.false.'
f_cb_ramp_option = 'step'
cb_ramp_factor = 1.0
cb_ramp_step_0steps = 80
cb_ramp_step_1steps = 10
cb_use_cuda = '.true.'


#---------------------------------------------------------------------------------------------------
def add_runtime_env(case_scripts_dir):
   """Append run-time environment variables to the case's env_mach_specific.xml
   so the batch job can find the ONNX Runtime CUDA provider and cuDNN."""
   ld_paths = f'{onnxruntime_path}/lib'
   if cudnn_lib_path: ld_paths += f':{cudnn_lib_path}'
   block = f'''
  <environment_variables>
    <env name="LD_LIBRARY_PATH">{ld_paths}:$ENV{{LD_LIBRARY_PATH}}</env>
  </environment_variables>
'''
   fname = os.path.join(case_scripts_dir, 'env_mach_specific.xml')
   with open(fname) as f: content = f.read()
   if 'onnxruntime' not in content:
      content = content.replace('</file>', block + '</file>')
      with open(fname, 'w') as f: f.write(content)
      print(f'added LD_LIBRARY_PATH for onnxruntime/cudnn to {fname}')
#---------------------------------------------------------------------------------------------------
print('\n  case : '+case+'\n')

if 'CPU' in arch : max_mpi_per_node,atm_nthrds  = 64,1 ; max_task_per_node = 64
if 'GPU' in arch : max_mpi_per_node,atm_nthrds  =  4,8 ; max_task_per_node = 32
atm_ntasks = max_mpi_per_node*num_nodes
#---------------------------------------------------------------------------------------------------
if newcase :
   case_scripts_dir=f'{case_dir}/{case}'
   if os.path.isdir(f'{case_dir}/{case}'): exit('\n'+clr.RED+f'This case already exists: \n{case_dir}/{case}'+clr.END+'\n')
   cmd = f'{src_dir}/cime/scripts/create_newcase -case {case} --script-root {case_scripts_dir} -compset {compset} -res {grid}  '
   if arch=='GNUCPU' : cmd += f' -mach pm-cpu -compiler gnu    -pecount {atm_ntasks}x{atm_nthrds} '
   if arch=='GNUGPU' : cmd += f' -mach pm-gpu -compiler gnugpu -pecount {atm_ntasks}x{atm_nthrds} '
   run_cmd(cmd)
os.chdir(f'{case_scripts_dir}')
if newcase :
   case_build_dir=f'{case_dir}/{case}/build'
   case_run_dir=f'{case_dir}/{case}/run'
   short_term_archive_root_dir=f'{case_dir}/{case}/archive'
   os.makedirs(case_build_dir, exist_ok=True)
   os.makedirs(case_run_dir, exist_ok=True)
   os.makedirs(short_term_archive_root_dir, exist_ok=True)
   run_cmd(f'./xmlchange EXEROOT={case_build_dir}')
   run_cmd(f'./xmlchange RUNDIR={case_run_dir}')
   run_cmd(f'./xmlchange DOUT_S_ROOT={short_term_archive_root_dir}')
   run_cmd('./xmlchange DOUT_S=FALSE')
   rest_option = 'ndays'
   run_cmd(f'./xmlchange REST_OPTION={rest_option}')
   run_cmd('./xmlchange REST_N=30')
   if 'max_mpi_per_node'  in locals(): run_cmd(f'./xmlchange MAX_MPITASKS_PER_NODE={max_mpi_per_node} ')
   if 'max_task_per_node' in locals(): run_cmd(f'./xmlchange MAX_TASKS_PER_NODE={max_task_per_node} ')

   # setup branch/hybrid
   if runtype == 'branch':
      run_cmd(f'./xmlchange --file env_run.xml --id RUN_TYPE   --val {runtype}') # 'branch' won't allow change model time steps
      run_cmd(f'./xmlchange --file env_run.xml --id RUN_REFDIR  --val /pscratch/sd/z/zeyuanhu/shared_e3sm/restart_files/{refdate}-{reftod}')
      run_cmd(f'./xmlchange --file env_run.xml --id GET_REFCASE --val TRUE')
      run_cmd(f'./xmlchange --file env_run.xml --id RUN_REFCASE --val E3SM_ML_ne4_rerun.F2010-MMF1')
      run_cmd(f'./xmlchange --file env_run.xml --id RUN_REFDATE --val {refdate}')
      run_cmd(f'./xmlchange --file env_run.xml --id RUN_REFTOD  --val {reftod}')
      run_cmd(f'./xmlchange --file env_run.xml --id RUN_STARTDATE --val {refdate}') # only used for startup or hybrid

#---------------------------------------------------------------------------------------------------
   # modify atm time step
   if dtime > 0: run_cmd(f'./xmlchange ATM_NCPL={int(24*3600/dtime)}')

   # updae user_nl_eam
   with open("user_nl_eam", "a") as _myfile:
       _myfile.write(f'''
&phys_ctl_nl
state_debug_checks = .true.
/

&radiation
do_aerosol_rad = .false.
/

&mmf_nn_emulator_nl
inputlength     = 1525
outputlength    = 368
cb_nn_var_combo = 'v4'
input_rh        = .true.
cb_torch_model  = '{f_torch_model}'
cb_spinup_step = {cb_spinup_step}
cb_partial_coupling = .false.
cb_partial_coupling_vars = 'ptend_t', 'ptend_q0001','ptend_q0002','ptend_q0003', 'ptend_u', 'ptend_v', 'cam_out_PRECC', 'cam_out_PRECSC', 'cam_out_NETSW', 'cam_out_FLWDS', 'cam_out_SOLS', 'cam_out_SOLL', 'cam_out_SOLSD', 'cam_out_SOLLD'
cb_do_ramp = {f_cb_do_ramp}
cb_ramp_option = '{f_cb_ramp_option}'
cb_ramp_factor = {cb_ramp_factor}
cb_ramp_step_0steps = {cb_ramp_step_0steps}
cb_ramp_step_1steps = {cb_ramp_step_1steps}
cb_strato_water_constraint = {f_cb_strato_water_constraint}
cb_use_cuda = {cb_use_cuda}
/

&cam_history_nl
fincl1 = 'DTPHYS', 'DQ1PHYS', 'DQ2PHYS', 'DQ3PHYS', 'DUPHYS', 'CLDICE', 'CLDLIQ'
fincl2 = 'PRECT', 'PRECC' 'LHFLX', 'SHFLX', 'TMQ', 'U850', 'T850', 'Z850', 'U500', 'T500', 'Z500', 'T', 'Q', 'U', 'V', 'CLDICE', 'CLDLIQ', 'DTPHYS', 'DQ1PHYS', 'DQ2PHYS', 'DQ3PHYS', 'DUPHYS'
avgflag_pertape = 'A','A'
nhtfrq = 0,-24
mfilt  = 0,1
/

                     ''')
#---------------------------------------------------------------------------------------------------
# Copy source code modification
if src_mod_atm :
   print('Source code mods')
   dir_src_mod = f'{case_scripts_dir}/SourceMods/src.eam/'
   for kf in [*glob.glob(f'{src_mod_atm_dir}/*.F90'), *glob.glob(f'{src_mod_atm_dir}/*.xml')]:
       print(f'COPY: {kf} --> {dir_src_mod}')
       shutil.copy(kf, dir_src_mod)
#---------------------------------------------------------------------------------------------------
if config :
   cpp_defs = ''
   cpp_defs += ' '+user_cpp+' '
   if cpp_defs != '':
      run_cmd(f'./xmlchange --append --id CAM_CONFIG_OPTS --val \" -cppdefs \' {cpp_defs} \'  \"')
   # for ClimSim's modified namelist_definition.xml
   if src_mod_atm :
      run_cmd(f'./xmlchange --append --id CAM_CONFIG_OPTS --val \" -usr_src {dir_src_mod} \"')
   run_cmd('./xmlchange PIO_NETCDF_FORMAT=\"64bit_data\" ')
   if clean : run_cmd('./case.setup --clean')
   run_cmd('./case.setup --reset')
   add_runtime_env(case_scripts_dir)
#---------------------------------------------------------------------------------------------------
if build :
  if debug_mode: run_cmd('./xmlchange --file env_build.xml --id DEBUG --val TRUE ')
  if clean : run_cmd('./case.build --clean')
  run_cmd('./case.build')

#---------------------------------------------------------------------------------------------------
if submit :
   if 'queue' in locals(): run_cmd(f'./xmlchange JOB_QUEUE={queue}')
   run_cmd(f'./xmlchange STOP_OPTION={stop_opt},STOP_N={stop_n},RESUBMIT={resub}')
   run_cmd(f'./xmlchange JOB_WALLCLOCK_TIME={walltime}')
   run_cmd(f'./xmlchange CHARGE_ACCOUNT={acct},PROJECT={acct}')
   continue_flag = 'TRUE' if continue_run else 'False'
   run_cmd(f'./xmlchange --file env_run.xml CONTINUE_RUN={continue_flag} ')
   #-------------------------------------------------------
   run_cmd('./case.submit')
#---------------------------------------------------------------------------------------------------
# Print the case name again
print(f'\n  case : {case}\n')
#---------------------------------------------------------------------------------------------------
