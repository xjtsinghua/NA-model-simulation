"""
千行API并行仿真系统 - 入口文件
整合 api_tools.py 和 lasvsim_sdk.py

功能：
- 交互式配置仿真参数
- 并行运行多个仿真任务
- 保存轨迹数据和结果
- 支持多种场景配置
"""

import sys
import os
import json
import time
import random
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor, as_completed
from typing import Dict, Tuple, Optional

sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import pandas as pd

from lasvsim_openapi.client import Client
from lasvsim_openapi.http_client import HttpConfig, APIError
from lasvsim_openapi.simulator_model import SimulatorConfig

import api_tools

import config_manager
from config_manager import load_config, save_config, setup_wizard, get_default_config, reset_to_defaults


class LightStatus:
    """信号灯状态类（替代整数）"""
    def __init__(self, status=0):
        self.current_signal = status  # 0=无信号灯, 1=红灯, 2=绿灯, 3=黄灯


ENDPOINT = 'http://localhost:8299'
TOKEN = ('eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJ1aWQiOjEzLCJvaWQiOjEwMSwibmFtZSI6IueGiuadsCIsImlkZW50aXR5Ijoibm9ybWFsIiwicGVybWlzc2lvbnMiOltdLCJpc3MiOiJ1c2VyIiwic3ViIjoiTGFzVlNpbSIsImV4cCI6MTc4Mjk2NTAxNywibmJmIjoxNzgwMzczMDE3LCJpYXQiOjE3ODAzNzMwMTcsImp0aSI6IjEzIn0.0HQPEvvPsiuIPD9LQFm87cQEqVTL9hH5eW6cHMsw-Gg')

MAX_RETRIES = 3
RETRY_DELAY = 5
SAVE_DIR = 'phd_data'
TIMESTAMP = ''

SIMULATION_CONFIGS = {
    # 清华周边（4个任务）
    'tsinghua_A': {'task_id': 15456, 'record_id': 71047},
    'tsinghua_B': {'task_id': 15496, 'record_id': 71648},
    'tsinghua_C': {'task_id': 15504, 'record_id': 71699},
    'tsinghua_D': {'task_id': 15517, 'record_id': 72045},
    
    # 亦庄1（4个任务）
    'yizhuang_A': {'task_id': 15457, 'record_id': 71053},
    'yizhuang_B': {'task_id': 15500, 'record_id': 71679},
    'yizhuang_C': {'task_id': 15533, 'record_id': 72375},
    'yizhuang_D': {'task_id': 15535, 'record_id': 72408},
}

ALL_RESULTS = []

# 直接导入 api_tools
import api_tools

# 尝试导入 newV2.Surr（控制类）
# 先将当前目录加入sys.path，确保能找到newV2和traffic_model
script_dir = os.path.dirname(os.path.abspath(__file__))
if script_dir not in sys.path:
    sys.path.insert(0, script_dir)

try:
    # 导入newV2模块
    import newV2
    Surr = newV2.Surr
    print("✓ newV2.Surr 导入成功")
except Exception as e:
    print(f"⚠ newV2.Surr 导入失败: {e}")
    import traceback
    traceback.print_exc()
    print("  将使用 api_tools.cosim 的内置控制")
    Surr = None


def init_simulator(task_id, record_id):
    """初始化仿真器（带重试机制）"""
    for attempt in range(MAX_RETRIES):
        try:
            cli = Client(HttpConfig(endpoint=ENDPOINT, token=TOKEN))
            new_record = cli.process_task.copy_record(task_id, record_id)
            simulator = cli.init_simulator_from_config(SimulatorConfig(
                scen_id=new_record.scen_id,
                scen_ver=new_record.scen_ver,
                sim_record_id=new_record.sim_record_id,
            ))
            return simulator, new_record
        except APIError as e:
            if attempt < MAX_RETRIES - 1:
                print(f"初始化失败，{RETRY_DELAY}秒后重试 ({attempt + 1}/{MAX_RETRIES})...")
                time.sleep(RETRY_DELAY)
            else:
                raise Exception(f"初始化仿真器失败（已重试{MAX_RETRIES}次）: {str(e)}")


def run_simulation(task_id, scenario='auto_drive', max_steps=600, num_ctrl_vehicles=1, control_test_vehicle=False, seed=None):
    """运行单个仿真
    
    使用 api_tools.cosim 进行共仿真
    使用 api_tools 中的工具函数获取数据
    """
    global ALL_RESULTS, TIMESTAMP
    
    # 确保TIMESTAMP已设置
    if not TIMESTAMP:
        TIMESTAMP = datetime.now().strftime('%Y%m%d_%H%M%S')
    
    if seed is None:
        seed = int(time.time() * 1000) % 1000000
    
    start_time = time.time()
    config = SIMULATION_CONFIGS[scenario]
    task_id_orig = config['task_id']
    record_id = config['record_id']
    
    task_save_dir = os.path.join(SAVE_DIR, scenario, TIMESTAMP, f'task_{task_id}')
    os.makedirs(task_save_dir, exist_ok=True)
    task_log_file = os.path.join(task_save_dir, f'task_{task_id}.log')
    
    class TaskLogger:
        def __init__(self, filename):
            self.terminal = sys.stdout
            self.log = open(filename, 'w', encoding='utf-8')
            self._closed = False
        
        def write(self, message):
            self.terminal.write(message)
            if not self._closed:
                try:
                    self.log.write(message)
                    self.log.flush()
                except ValueError:
                    self._closed = True
        
        def flush(self):
            self.terminal.flush()
            if not self._closed:
                try:
                    self.log.flush()
                except ValueError:
                    self._closed = True
    
    logger = TaskLogger(task_log_file)
    sys.stdout = logger
    
    def log_separator(char='=', length=70):
        print(char * length)
    
    def log_step_header(step, max_steps):
        print()
        log_separator('=', 70)
        print(f"  🚗 STEP {step:4d} / {max_steps:4d}  🚗")
        log_separator('=', 70)
        print()
    
    def log_vehicle_header(veh_id, index, total):
        print()
        log_separator('-', 70)
        print(f"  🚙 车辆 {index}/{total}: {veh_id}")
        log_separator('-', 70)
    
    def log_key_value(key, value, indent=4):
        print(f"{' ' * indent}│ {key:15s}: {value}")
    
    try:
        print()
        log_separator('*', 70)
        print("  🎯 仿真任务启动")
        log_separator('*', 70)
        print(f"  场景: {scenario}")
        print(f"  配置: 控制{num_ctrl_vehicles}辆车, 控制测试车={control_test_vehicle}")
        print(f"  步数: {max_steps}")
        log_separator('*', 70)
        print()
        
        print(f"[Task {task_id}] 初始化...")
        simulator, new_record = init_simulator(task_id_orig, record_id)
        
        test_veh = '测试车辆1'
        
        print(f"[Task {task_id}] 获取车辆...")
        test_vehicle_list = simulator.get_test_vehicle_id_list()
        print(f"[Task {task_id}] 找到{len(test_vehicle_list.list)}个车辆")
        
        cosim = api_tools.cosim(vehicle_id=test_veh, seed=seed)
        cosim.abnormal_work = True
        
        print(f"[Task {task_id}] 开始{max_steps}步仿真...")
        print(f"[Task {task_id}] 配置: 控制{num_ctrl_vehicles}辆车, 控制测试车={control_test_vehicle}")
        
        trajectory_data = []
        abnormal_veh_dict = {}  # 初始化异常行为字典
        
        for step in range(max_steps):
            step_start = time.time()
            
            log_step_header(step, max_steps)
            
            all_data = api_tools.getallvehicle(simulator)
            all_pos = cosim.allvehs_info = api_tools.get_allvehs_position(simulator, test_vehicle_list.list[0])
            static_paths = api_tools.get_ref_paths(simulator, test_veh)
            cosim.update(static_paths, all_pos)
            cosim.all_data = all_data
            
            # 异常行为触发逻辑
            if cosim.abnormal_work:
                abnormal_veh_dict = cosim.ctrl_abnormal_veh(all_pos)
            
            if not cosim.vehicle_id_list_new:
                # 首次初始化控制车辆列表
                api_tools.config_dict['ctrl_vnum'] = num_ctrl_vehicles
                api_tools.config_dict['ctrl_npc'] = True
                ctrl_veh_ids = api_tools.get_ctrl_vehs(test_veh, all_pos, num_ctrl_vehicles)
                cosim.vehicle_id_list_new = ctrl_veh_ids
                
                print()
                print("  📋 控制车辆列表:")
                for i, veh_id in enumerate(ctrl_veh_ids, 1):
                    print(f"     {i}. {veh_id}")
                print()
                
                # 创建初始 Surr 列表
                for veh_id in ctrl_veh_ids:
                    veh_info = api_tools.get_veh_dict(simulator, veh_id)
                    if Surr:
                        cosim.ctrl_vehs.append(Surr(veh_id, veh_info, {}))
                    else:
                        print(f"⚠ 无法创建 Surr 对象，veh_id={veh_id}")

            # 只增加不减少：动态添加异常行为车辆到控制列表（保证轨迹连续）
            if abnormal_veh_dict:
                existing_ids = [veh.id for veh in cosim.ctrl_vehs]
                for veh_id in abnormal_veh_dict.keys():
                    if veh_id not in existing_ids:
                        veh_info = api_tools.get_veh_dict(simulator, veh_id)
                        if Surr:
                            cosim.ctrl_vehs.append(Surr(veh_id, veh_info, {}))
                            print(f'  ➕ 添加异常行为车辆: {veh_id} (行为 {abnormal_veh_dict[veh_id]})')
                        if veh_id not in cosim.vehicle_id_list_new:
                            cosim.vehicle_id_list_new.append(veh_id)
            
            leader_veh = None
            leader_u = 0
            if cosim.leader_id and cosim.ctrl_vehs:
                leader_veh_list = [v for v in cosim.ctrl_vehs if v.id == cosim.leader_id]
                if leader_veh_list:
                    leader_veh = leader_veh_list[0]
                    leader_u = getattr(leader_veh, 'u', 0)
            
            for idx, veh in enumerate(cosim.ctrl_vehs, 1):
                log_vehicle_header(veh.id, idx, len(cosim.ctrl_vehs))
                
                # 获取上一帧的实际加速度
                pre_acc_real = getattr(cosim, 'pre_acc_real', {})
                prev_acc = pre_acc_real.get(veh.id, 0)
                
                # 车辆唯一标识：task_id-车辆序号
                track_id = f"{task_id}_{idx}"
                
                veh_info = api_tools.get_veh_info(simulator, veh.id)
                static_paths = api_tools.get_ref_paths(simulator, veh.id)
                veh_nav_info = api_tools.getNavinfo(simulator, veh.id).navigation_info
                veh_nav_list = veh_nav_info.link_nav

                nav_res = simulator.get_idc_vehicle_nav(veh.id)
                veh_mov_id = nav_res.next_movement_id
                dis_to_next_junction = nav_res.dis_to_next_junction
                next_junction = nav_res.next_junction_id
                try:
                    move_list = simulator.get_movement_list(next_junction).list
                    direction = [item for item in move_list if item.movement_id == veh_mov_id][0].flow_direction
                except:
                    move_list = []
                    direction = ''
                nav_info = (veh_nav_list, direction)
                print(f'next_junction:{next_junction},move_list长度:{len(move_list)},direction:{direction}')
                
                # light_status = LightStatus(0)  # 0=无信号灯
                # if hasattr(veh, 'junction_id') and veh.junction_id:
                #     dis_to_next_junction = 0
                # else:
                #     dis_to_next_junction = 100
                try:
                    if veh_mov_id==None:light_status=[]
                    else:
                        light_status=simulator.get_movement_signal(veh_mov_id)
                except:
                    light_status=[]
                
                is_ego_leader = veh.id == cosim.leader_id
                
                # 设置当前车辆的异常行为信息
                if cosim.abnormal_work:
                    cosim.abnormal_beha_info(veh, abnormal_veh_dict)
                
                case_info = {
                    'test_veh_id': test_veh,
                    'i_beha': [cosim.i_beha],
                    'is_ego_leader': is_ego_leader,
                    'v_leader': leader_u,  # 前车速度
                    'v_ego': getattr(veh, 'u', 0),  # ego车速度
                    'lane_i_ego': getattr(cosim, 'ego_lane_idx', 0),  # ego车道索引
                }
                
                res_value = veh.update(
                    cosim.peds_info, veh_info, all_pos, all_data, light_status, dis_to_next_junction, static_paths, nav_info, [1,1,1,1],
                    i_beha=cosim.i_beha, 
                    case_info=case_info, 
                    ego_veh=cosim.ctrl_vehs[0] if cosim.ctrl_vehs else None
                )
                
                print(f"\n  📊 车辆状态:")
                log_key_value("位置X", f"{getattr(veh, 'x', 0):.2f} m")
                log_key_value("位置Y", f"{getattr(veh, 'y', 0):.2f} m")
                log_key_value("速度", f"{getattr(veh, 'u', 0):.2f} m/s")
                log_key_value("加速度", f"{getattr(veh, 'acc', 0):.2f} m/s²")
                log_key_value("是主车", "✓ 是" if is_ego_leader else "✗ 否")
                log_key_value("参考速度", f"{getattr(veh, 'ref_u', 0):.2f} m/s")
                
                # 获取控制值和车辆状态
                steer = res_value['control_value'][1] if 'control_value' in res_value else 0
                lon_acc = res_value['control_value'][0] if 'control_value' in res_value else 0
                sel_idx = res_value.get('sel_idx', 0)
                
                # 从API获取实际加速度
                move_info = veh_info[1]
                real_acc = getattr(move_info, 'u_acc', 0)
                
                # 获取前车信息
                vcl_dis = getattr(veh, 'vcl_real_dis', 0)
                vcl_u = getattr(veh, 'vcl_u', 0)
                
                # 计算实际jerk（基于实际加速度）
                real_jerk = abs(real_acc - prev_acc)
                
                # 更新上一帧实际加速度
                if not hasattr(cosim, 'pre_acc_real'):
                    cosim.pre_acc_real = {}
                cosim.pre_acc_real[veh.id] = real_acc
                
                print(f"\n  🎮 控制输出:")
                log_key_value("方向盘转角", f"{steer:.4f} rad")
                log_key_value("纵向加速度", f"{lon_acc:.4f} m/s²")
                log_key_value("前车距离", f"{vcl_dis:.2f} m")
                log_key_value("前车速度", f"{vcl_u:.2f} m/s")
                
                trajectory_data.append({
                    'id': veh.id,
                    'frame': step,
                    'track_id': track_id,
                    'x': getattr(veh, 'x', 0),
                    'y': getattr(veh, 'y', 0),
                    'phi': getattr(veh, 'phi', 0),
                    'u': getattr(veh, 'u', 0),
                    'target_v': getattr(veh, 'target_v', 0),
                    'ref_u': getattr(veh, 'ref_u', 0),
                    'veh_acc': real_acc,
                    'ctrl_acc': lon_acc,
                    'steer': steer,
                    'lane_idx': getattr(veh, 'lane_idx', 0),
                    'sel_idx': sel_idx,
                    'ref_x': getattr(veh, 'ref_x', 0),
                    'ref_y': getattr(veh, 'ref_y', 0),
                    'dis': vcl_dis,
                    'leader_u': vcl_u,
                    'TTC': getattr(veh, 'TTC', 0),
                    'jerk': getattr(veh, 'jerk', 0),
                    'real_jerk': real_jerk,
                    'i_beha': cosim.i_beha,
                    'ab_times': getattr(veh, 'abnormal_run_time', 0),
                })
                
                should_control = (veh.id != cosim.vehicle_id) or control_test_vehicle
                if should_control:
                    print(f"\n  ⚙️  应用控制指令...")
                    simulator.set_vehicle_control_info(
                        veh.id,
                        ste_wheel=steer,
                        lon_acc=lon_acc
                    )
                    print(f"  ✓ 已发送控制指令")
            
            step_time = time.time() - step_start
            print()
            print("  " + "─" * 68)
            print(f"  ⏱️  Step {step} 耗时: {step_time:.3f}s")
            if step % 20 == 0:
                print(f"[Task {task_id}] Step {step}/{max_steps} ({step_time:.2f}s)")
            print("  " + "─" * 68)
            
            step_res = simulator.step()
            
            print()
            print(f"  📨 仿真步执行结果: {step_res.message}")
            
            if step_res.message in ["已结束", "未通过"]:
                print()
                log_separator('!', 70)
                print(f"  🏁 仿真结束: {step_res.message}")
                log_separator('!', 70)
                break
        
        execution_time = time.time() - start_time
        
        print()
        log_separator('*', 70)
        print(f"  🎉 仿真完成! 总耗时: {execution_time:.2f}s")
        print(f"  📊 总步数: {step + 1}")
        log_separator('*', 70)
        
        df = pd.DataFrame(trajectory_data)
        csv_file = os.path.join(task_save_dir, f'trajectory_{task_id}.csv')
        
        try:
            df.to_csv(csv_file, index=False, encoding='utf-8-sig')
            print(f"[Task {task_id}] 轨迹已保存: {csv_file}")
            csv_saved = True
        except Exception as csv_err:
            print(f"[Task {task_id}] ⚠ CSV保存失败: {csv_err}")
            csv_file = None
            csv_saved = False
        
        result_data = {
            'task_id': task_id,
            'scenario': scenario,
            'success': True,
            'steps': step + 1,
            'time': execution_time,
            'task_id_api': task_id_orig,
            'record_id': new_record.new_record_id,
            'csv_file': csv_file,
            'log_file': task_log_file,
            'url': f'https://qianxing.risenlighten.com/#/configuration/circleTask?id={task_id_orig}&record_id={new_record.new_record_id}'
        }
        
        result_file = os.path.join(task_save_dir, f'result_{task_id}.json')
        with open(result_file, 'w', encoding='utf-8') as f:
            json.dump(result_data, f, indent=2, ensure_ascii=False)
        
        ALL_RESULTS.append(result_data)
        
        cosim.ctrl_vehs.clear()
        simulator.stop()
        
        sys.stdout = logger.terminal
        logger.log.close()
        
        return result_data
        
    except Exception as e:
        execution_time = time.time() - start_time
        import traceback
        import io
        
        print()
        log_separator('!', 70)
        print(f"  ❌ 错误发生!")
        print(f"  错误类型: {type(e).__name__}")
        print(f"  错误信息: {str(e)}")
        log_separator('!', 70)
        traceback.print_exc()
        
        # 将完整错误信息写入日志
        try:
            error_log_file = os.path.join(task_save_dir, 'error.log')
            with open(error_log_file, 'w', encoding='utf-8') as f:
                f.write(f"错误时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write(f"场景: {scenario}\n")
                f.write(f"任务ID: {task_id}\n")
                f.write(f"错误类型: {type(e).__name__}\n")
                f.write(f"错误信息: {str(e)}\n\n")
                f.write("详细堆栈:\n")
                traceback.print_exc(file=f)
        except Exception as log_error:
            print(f"  ⚠ 写入错误日志失败: {log_error}")
        
        result_data = {
            'task_id': task_id,
            'scenario': scenario,
            'success': False,
            'error': f"{type(e).__name__}: {str(e)}",
            'time': execution_time,
            'log_file': task_log_file,
            'csv_file': csv_file if 'csv_file' in dir() else None
        }
        ALL_RESULTS.append(result_data)
        
        sys.stdout = logger.terminal
        logger._closed = True
        try:
            logger.log.close()
        except:
            pass
        
        try:
            simulator.stop()
        except:
            pass
        
        return result_data


def save_results():
    """保存所有结果"""
    if not ALL_RESULTS:
        print("没有结果需要保存")
        return
    
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    
    for result in ALL_RESULTS:
        scenario = result.get('scenario', 'unknown')
        scenario_dir = os.path.join(SAVE_DIR, scenario, timestamp)
        os.makedirs(scenario_dir, exist_ok=True)
        
        result_file = os.path.join(scenario_dir, f"result_{result['task_id']}_{timestamp}.json")
        with open(result_file, 'w', encoding='utf-8') as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
    
    print(f"已保存 {len(ALL_RESULTS)} 个结果到 {SAVE_DIR}/{scenario}")


def get_valid_input(prompt, input_type=int, default=None, min_val=None, max_val=None):
    """获取有效的用户输入"""
    while True:
        try:
            if default is not None:
                user_input = input(f"{prompt} [{default}]: ").strip()
                if not user_input:
                    return default
            else:
                user_input = input(f"{prompt}: ").strip()
            
            if input_type == int:
                value = int(user_input)
            elif input_type == float:
                value = float(user_input)
            else:
                value = user_input
            
            if min_val is not None and value < min_val:
                print(f"⚠️  值不能小于 {min_val}")
                continue
            if max_val is not None and value > max_val:
                print(f"⚠️  值不能大于 {max_val}")
                continue
            
            return value
        except ValueError:
            print(f"⚠️  无效输入")

# "tsinghua_A", "tsinghua_B", "tsinghua_C", "tsinghua_D"
# "yizhuang_A", "yizhuang_B", "yizhuang_C", "yizhuang_D"
#yizhuang_A,yizhuang_B,yizhuang_C,yizhuang_D
def get_builtin_defaults_in_main():
    """获取内置默认配置（供main函数使用）"""
    return {
        'num_tasks': 180,
        'max_workers': 6,
        'max_steps': 600,
        'scenario': ["tsinghua_A", "tsinghua_B", "tsinghua_C", "tsinghua_D"],
        'retries': MAX_RETRIES,
        'delay': RETRY_DELAY,
        'num_ctrl_vehicles': 10,
        'control_test_vehicle': True,
        'use_thread_pool': False
    }


def interactive_config():
    """交互式配置函数"""
    print("\n" + "="*60)
    print("   千行API并行仿真系统 - 交互式配置")
    print("="*60)
    
    print("\n📋 场景配置")
    print("-" * 60)
    
    if not SIMULATION_CONFIGS:
        print("❌ 没有可用的场景配置")
        return None
    
    print("可用的场景:")
    for i, (name, config) in enumerate(SIMULATION_CONFIGS.items(), 1):
        print(f"  {i}. {name} (task_id: {config['task_id']}, record_id: {config['record_id']})")
    
    print("\n场景选择模式:")
    print("  1. 单个场景")
    print("  2. 所有场景轮询")
    scenario_mode = get_valid_input("选择模式", int, 1, 1, 2)
    
    if scenario_mode == 1:
        print(f"\n请选择场景编号 (1-{len(SIMULATION_CONFIGS)}): ", end="")
        scenario_idx = get_valid_input("", int, 1, 1, len(SIMULATION_CONFIGS))
        selected_scenario = [list(SIMULATION_CONFIGS.keys())[scenario_idx - 1]]
        print(f"✓ 已选择场景: {selected_scenario[0]}")
    else:
        selected_scenario = list(SIMULATION_CONFIGS.keys())
        print(f"✓ 已选择所有场景: {', '.join(selected_scenario)}")
    
    print("\n📊 任务配置")
    print("-" * 60)
    
    num_tasks = get_valid_input("请输入任务数量", int, default=4, min_val=1, max_val=100)
    print(f"✓ 任务数量: {num_tasks}")
    
    print("\n🔧 并行方式选择")
    print("-" * 60)
    print("  1. ThreadPoolExecutor (线程池 - 推荐)")
    print("  2. ProcessPoolExecutor (进程池)")
    executor_type = get_valid_input("选择并行方式", int, default=2, min_val=1, max_val=2)
    use_thread_pool = (executor_type == 2)
    print(f"✓ 使用: {'线程池' if use_thread_pool else '进程池'}")
    
    max_workers = get_valid_input("请输入并行数 (建议2-4)", int, default=4, min_val=1, max_val=10)
    print(f"✓ 并行数: {max_workers}")
    
    max_steps = get_valid_input("请输入仿真步数", int, default=1600, min_val=1, max_val=10000)
    print(f"✓ 仿真步数: {max_steps}")
    
    print("\n🚗 车辆控制配置")
    print("-" * 60)
    
    num_ctrl_vehicles = get_valid_input("请输入控制车辆数量", int, default=1, min_val=1, max_val=10)
    print(f"✓ 控制车辆数量: {num_ctrl_vehicles}")
    
    control_test_vehicle_input = input("是否控制测试车? (y/n) [n]: ").strip().lower()
    control_test_vehicle = (control_test_vehicle_input == 'y')
    print(f"✓ 控制测试车: {'是' if control_test_vehicle else '否'}")
    
    config = {
        'num_tasks': num_tasks,
        'max_workers': max_workers,
        'max_steps': max_steps,
        'scenario': selected_scenario,
        'retries': MAX_RETRIES,
        'delay': RETRY_DELAY,
        'num_ctrl_vehicles': num_ctrl_vehicles,
        'control_test_vehicle': control_test_vehicle,
        'use_thread_pool': use_thread_pool
    }
    
    print("\n📝 配置总结")
    print("="*60)
    print(f"  场景: {', '.join(config['scenario']) if isinstance(config['scenario'], list) else config['scenario']}")
    print(f"  任务数: {config['num_tasks']}")
    print(f"  并行方式: {'线程池' if config['use_thread_pool'] else '进程池'}")
    print(f"  并行数: {config['max_workers']}")
    print(f"  仿真步数: {config['max_steps']}")
    print(f"  控制车辆数: {config['num_ctrl_vehicles']}")
    print(f"  控制测试车: {'是' if config['control_test_vehicle'] else '否'}")
    print("="*60)
    
    confirm = input("\n确认配置? (y/n) [y]: ").strip().lower()
    if confirm == 'n':
        print("\n⚠️  取消运行")
        return None
    
    return config


def main(interactive=False, setup=False):
    """主函数
    
    Args:
        interactive: 是否使用交互式配置
        setup: 是否使用设置向导
    """
    global TIMESTAMP
    
    print("=" * 60)
    print("   千行API并行仿真系统")
    print("=" * 60)
    
    print("\n依赖已导入完成")
    
    TIMESTAMP = datetime.now().strftime('%Y%m%d_%H%M%S')
    os.makedirs(SAVE_DIR, exist_ok=True)
    
    # 设置向导模式
    if setup:
        print("\n进入设置向导模式...")
        config = setup_wizard()
        if config is not None:
            print("\n配置已保存！")
        return
    
    # 交互式配置模式
    if interactive:
        print("\n进入交互式配置模式...")
        config = interactive_config()
    else:
        # 使用保存的配置或内置默认值
        saved = load_config()
        if saved:
            print("\n使用保存的配置直接运行仿真...")
            config = saved
        else:
            print("\n首次运行，使用内置默认配置...")
            config = get_builtin_defaults_in_main()
        
        print("\n📝 当前配置")
        print("="*60)
        print(f"  场景: {', '.join(config['scenario']) if isinstance(config['scenario'], list) else config['scenario']}")
        print(f"  任务数: {config['num_tasks']}")
        print(f"  并行数: {config['max_workers']}")
        print(f"  仿真步数: {config['max_steps']}")
        print(f"  控制车辆数: {config['num_ctrl_vehicles']}")
        print("="*60)
        print("\n💡 提示: 使用 '-s' 或 '--setup' 可修改配置")
    
    if config is None:
        return
    
    print(f"\n{'='*60}")
    print(f"开始 {config['num_tasks']} 个并行仿真")
    print(f"{'='*60}")
    
    start_time_total = time.time()
    
    ExecutorClass = ThreadPoolExecutor if config['use_thread_pool'] else ProcessPoolExecutor
    with ExecutorClass(max_workers=config['max_workers']) as executor:
        futures = []
        for i in range(config['num_tasks']):
            scenario = config['scenario'][i % len(config['scenario'])]
            future = executor.submit(
                run_simulation,
                i,
                scenario,
                config['max_steps'],
                config['num_ctrl_vehicles'],
                config['control_test_vehicle']
            )
            futures.append(future)
        
        for future in as_completed(futures):
            result = future.result()
            
            status = "[OK]" if result['success'] else "[FAIL]"
            print(f"\n{status} Task {result['task_id']} ({result.get('scenario', 'unknown')})")
            print(f"   步数: {result.get('steps', 0)}")
            print(f"   时间: {result.get('time', 0):.2f}s")
            if result['success']:
                print(f"   CSV: {result.get('csv_file', 'N/A')}")
                print(f"   日志: {result.get('log_file', 'N/A')}")
            else:
                print(f"   错误: {result.get('error', 'Unknown')[:100]}")
    
    print(f"\n保存所有结果...")
    save_results()
    
    total_time = time.time() - start_time_total
    
    print("\n" + "="*60)
    print(f"🎉 全部完成! 总时间: {total_time:.2f}s")
    print(f"📁 结果目录: {SAVE_DIR}")
    print("="*60)


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(
        description='千行API并行仿真系统',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='''
示例:
  python simulation_main.py           # 使用保存的配置运行
  python simulation_main.py -s        # 修改配置（设置向导）
  python simulation_main.py -i        # 交互式配置
  python simulation_main.py --reset     # 重置为默认配置
        '''
    )
    parser.add_argument('-i', '--interactive', action='store_true', 
                        help='使用交互式配置（默认使用保存的配置）')
    parser.add_argument('-s', '--setup', action='store_true', 
                        help='打开设置向导修改配置')
    parser.add_argument('--reset', action='store_true', 
                        help='重置配置为默认值')
    args = parser.parse_args()
    
    if args.reset:
        print("重置配置...")
        reset_to_defaults()
        print("✓ 配置已重置")
    else:
        main(interactive=args.interactive, setup=args.setup)