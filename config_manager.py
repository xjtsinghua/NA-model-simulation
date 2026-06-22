"""
配置文件管理器
保存和加载仿真配置
"""

import os
import json

CONFIG_FILE = os.path.join(os.path.dirname(__file__), 'simulation_config.json')


def load_config():
    """加载配置文件"""
    if os.path.exists(CONFIG_FILE):
        try:
            with open(CONFIG_FILE, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception as e:
            print(f"⚠ 加载配置失败: {e}")
    return None


def save_config(config):
    """保存配置到文件"""
    try:
        with open(CONFIG_FILE, 'w', encoding='utf-8') as f:
            json.dump(config, f, indent=2, ensure_ascii=False)
        print(f"✓ 配置已保存到: {CONFIG_FILE}")
        return True
    except Exception as e:
        print(f"⚠ 保存配置失败: {e}")
        return False


def get_default_config():
    """获取默认配置 - 从配置文件读取或使用内置默认值"""
    saved_config = load_config()
    
    if saved_config:
        print(f"✓ 从配置文件加载默认设置")
        return saved_config
    
    print(f"✓ 使用内置默认设置")
    return get_builtin_defaults()


def get_builtin_defaults():
    """获取内置默认配置"""
    return {
        'num_tasks': 4,
        'max_workers': 4,
        'max_steps': 1600,
        'scenario': ['tsinghua_A','tsinghua_B','tsinghua_C','tsinghua_D'],
        'seed': 42,
        'retries': 3,
        'delay': 5,
        'num_ctrl_vehicles': 1,
        'control_test_vehicle': True,
        'use_thread_pool': True
    }


def reset_to_defaults():
    """重置为默认配置"""
    default_config = get_builtin_defaults()
    save_config(default_config)
    return default_config


def get_valid_input(prompt, value_type, default=None, min_val=None, max_val=None):
    """获取用户输入并验证"""
    while True:
        user_input = input(f"{prompt}: ").strip()
        
        if not user_input:
            if default is not None:
                return default
            continue
        
        try:
            value = value_type(user_input)
            
            if min_val is not None and value < min_val:
                print(f"  ⚠ 值不能小于 {min_val}")
                continue
            if max_val is not None and value > max_val:
                print(f"  ⚠ 值不能大于 {max_val}")
                continue
            
            return value
        except ValueError:
            print(f"  ⚠ 请输入有效的 {value_type.__name__} 类型")


def setup_wizard():
    """场景选择向导"""
    import sys
    sys.path.insert(0, os.path.dirname(__file__))
    try:
        from simulation_main import SIMULATION_CONFIGS
    except ImportError:
        print("⚠ 无法导入 SIMULATION_CONFIGS，使用空字典")
        SIMULATION_CONFIGS = {}
    
    print("\n" + "="*60)
    print("   🎯 仿真场景选择")
    print("="*60)
    
    print("\n📋 当前可用场景:")
    print("-" * 60)
    for i, (name, config) in enumerate(SIMULATION_CONFIGS.items(), 1):
        print(f"  {i}. {name}")
    
    print("\n" + "-" * 60)
    
    current = load_config() or get_builtin_defaults()
    
    print(f"\n当前场景: {current.get('scenario', ['tsinghua_A'])}")
    print("请选择场景编号: ", end="")
    scenario_idx = get_valid_input("", int, 1, 1, len(SIMULATION_CONFIGS))
    selected_scenario = [list(SIMULATION_CONFIGS.keys())[scenario_idx - 1]]
    print(f"✓ 已选择: {selected_scenario[0]}")
    
    new_config = current.copy()
    new_config['scenario'] = selected_scenario
    
    save_config(new_config)
    
    print("\n✅ 配置已保存，下次运行将直接执行")
    print("   如需修改场景，请重新运行: python simulation_main.py -s")
    
    return new_config