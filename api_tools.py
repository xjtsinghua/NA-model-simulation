import math
import numpy as np
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional,Tuple
import pandas as pd
import os
import datetime
import random
from traffic_model.utils.other_controler import track_pid_1 as PID


config_dict= {
    'ctrl_vnum': 10,  # 控制车辆数量
    'ctrl_npc': False,
}

keyword_d={
    1:'OOR',
    2:'SUB',
    3:'DOL',
    4: 'OORH',
    5: 'SUBH',
    6: 'DOLH',
}

abnormal_behv_str={1:'加塞',2:'向右超车',3:'连续换道',4:'压线行驶',5:'骑线行驶',
                   6:'变速行驶',7:'慢车道高速行驶',8:'快车道慢速行驶',9:'快车道停车',10:'急刹车',
                   11:'车道内倒车',12:'蛇形驾驶',13:'龟速驾驶',14:"不按导向行驶"}


def getallvehicle(simulator) -> list:
    all_vehicles_id = simulator.get_vehicle_id_list()
    test_vehicles_id=simulator.get_test_vehicle_id_list()
    all_vehicles_id = all_vehicles_id.list
    test_vehicles_id=test_vehicles_id.list
    veh_base_info = simulator.get_vehicle_base_info(all_vehicles_id).info_dict
    veh_mov_info = simulator.get_vehicle_moving_info(all_vehicles_id).moving_info_dict
    veh_pos_info = simulator.get_vehicle_position(all_vehicles_id).position_dict
    return [all_vehicles_id,test_vehicles_id, veh_base_info, veh_pos_info, veh_mov_info]

def get_allvehs_position(simulator,veh_id) -> list:
    id, test_id,base, pos, mov = getallvehicle(simulator)
    if veh_id not in test_id:
        # ===============测试车辆在api列表中没有
        print(test_id, veh_id)
        veh_id = test_id[0]

    key_veh = pos.get(veh_id)
    if key_veh.segment_id:
        allvehs_info = [{k: (pos[k], mov[k], base[k])} for k in pos if pos[k].segment_id == key_veh.segment_id]
    else:
        allvehs_info = [{k: (pos[k], mov[k], base[k])} for k in pos if
                        pos[k].junction_id == key_veh.junction_id and True]

    return allvehs_info

def get_ctrl_vehs(veh_id,all_vehs_pos: list,ctr_vnum=1):

    def get_manha_dis(val1: dict, val2: dict):  # 转成自车坐标系计算曼哈顿距离
        val1_x=list(val1.values())[0][0].point.x
        val1_y=list(val1.values())[0][0].point.y
        val2_x = list(val2.values())[0][0].point.x
        val2_y = list(val2.values())[0][0].point.y
        val2_phi=list(val2.values())[0][0].phi
        new_x, new_y = world_to_self_car(val1_x, val1_y, val2_x, val2_y, val2_phi)[:2]
        return (abs(new_x) + abs(new_y))
    if veh_id in [list(item.keys())[0] for item in all_vehs_pos]:print(f"{veh_id} 在列表中")
    else:print(f"{veh_id} 不在列表中")
    key_veh =list(filter(lambda d: all(k == veh_id for k,v in d.items()), all_vehs_pos))[0]

    dis_define = 100
    if config_dict['ctrl_npc']:
        vehs_all = [item for item in all_vehs_pos if
                    get_manha_dis(item, key_veh) < dis_define and list(item.keys())[0][0]!='环' ]

    else:
        vehs_all = [item for item in all_vehs_pos if get_manha_dis(item, key_veh) < dis_define and list(item.keys())[0][0]!='n' ]

    def _get_nearest_vehs(vehs, num=9):
        return sorted(vehs, key=lambda item: math.sqrt((list(item.values())[0][0].point.x - list(key_veh.values())[0][0].point.x) ** 2 +
                                                       (list(item.values())[0][0].point.y - list(key_veh.values())[0][0].point.y) ** 2))[:min(len(vehs), num)]

    if ctr_vnum==1:ctr_vnum=config_dict['ctrl_vnum']
    vehs_nearest = _get_nearest_vehs(vehs_all, ctr_vnum)
    vehs_id_nearest = [list(item.keys())[0] for item in vehs_nearest]

    return vehs_id_nearest



def get_ref_paths(simulator,veh_id):
    return simulator.get_vehicle_reference_lines(veh_id)

def get_nav_info(simulator,veh_id):
    return simulator.get_vehicle_navigation_info(veh_id)

def get_plan_info(simulator,veh_id):
    return simulator.get_vehicle_planning_info(veh_id)

def world_to_self_car( world_x, world_y, car_x, car_y, car_heading):
    R = [[math.cos(car_heading), math.sin(car_heading), 0],
         [-math.sin(car_heading), math.cos(car_heading), 0], [0, 0, 1]]
    ego_coord_point = np.array(R) @ np.array(
        [[world_x - car_x], [world_y - car_y], [car_heading]]).flatten()

    return ego_coord_point


def get_veh_dict(simulator,veh_id) -> dict:
    veh_base = simulator.get_vehicle_base_info([veh_id]).info_dict

    veh_pos = simulator.get_vehicle_position([veh_id]).position_dict

    # print("veh_pos_dis_to_link_end",list(veh_pos.values())[0].dis_to_link_end)

    return dict(Length=list(veh_base.values())[0].base_info.length,
                Width=list(veh_base.values())[0].base_info.width,
                Weight=list(veh_base.values())[0].base_info.weight,
                # max_dec=veh_base.max_dec,
                # max_acc=veh_base.max_acc,
                link_id=list(veh_pos.values())[0].link_id,
                veh_id=veh_id)

def get_veh_info(simulator,veh_id)->tuple:
    veh_pos = simulator.get_vehicle_position([veh_id]).position_dict
    veh_mov = simulator.get_vehicle_moving_info([veh_id]).moving_info_dict
    pos_Info = list(veh_pos.values())[0]
    move_Info = list(veh_mov.values())[0]

    return (pos_Info,move_Info)

def get_veh_ctlVal(simulator,veh_id)->tuple:
    ctl_val = simulator.get_vehicle_control_info([veh_id]).control_info_dict[veh_id]
    lon_acc = ctl_val.lon_acc
    ste_wheel = ctl_val.ste_wheel

    return (lon_acc,ste_wheel)

def getNavinfo(simulator,veh_id):
    nav_info=simulator.get_vehicle_navigation_info(veh_id)
    return nav_info

def getPercepinfo(simulator,veh_id):#获得感知
    nav_info=simulator.get_vehicle_perception_info(veh_id)
    return nav_info

@dataclass
class VehicleState:
    obj_id: str
    x: float
    y: float
    heading: float  # radians
    u: float        # longitudinal velocity (body frame)
    v: float        # lateral velocity (body frame)
    length: float
    width: float
    height: float   # usually not needed for 2D TTC

@dataclass
class cosim:
    # --- 可配置参数 (初始化时可修改) ---
    vehicle_id: str = 'ego'  # 支持外部传入，如 vehicle_id=test_veh
    key_ab_veh_id: str = ''
    leader_id: str = ''
    test_type: str = 'abnormal_vs'  # normal_vs, ablation_vs, abnormal_vs, success_rate_vs
    map_style: int = 0  # 0: sg1-lk1-la1, 1: were-were-were-ewer
    t_total: int = 80
    ctrl_vnum: int = 1
    lane_num: int = 0
    sel_idx: int = 0
    kde: int = 0   #关键减速事件
    count_bool: bool = True
    abnormal_work: bool = True
    seed: int = 99  # 将随机种子作为参数，更灵活

    # --- 状态标志 ---
    i_beha: int = 0
    ctrl_npc: bool = False
    run_qifa: bool = False
    qifa_done: bool = False
    qifa_trigged: bool = False
    ego_position_type: str = 'lane'

    # --- 列表数据 (关键修复：使用 default_factory 避免共享) ---
    vehicle_id_list_new: List[Any] = field(default_factory=list)
    ctrl_vehs: List[Any] = field(default_factory=list)
    happended_beha_list: List[Any] = field(default_factory=list)
    all_beha_happen: List[Any] = field(default_factory=list)
    peds_info: List[Any] = field(default_factory=list)
    allvehs_info: List[Any] = field(default_factory=list)
    beha_list: List[Any] = field(default_factory=list)
    x_list: List[float] = field(default_factory=list)
    y_list: List[float] = field(default_factory=list)
    u_list: List[float] = field(default_factory=list)
    phi_list: List[float] = field(default_factory=list)
    acc_list: List[float] = field(default_factory=list)
    idx_list: List[int] = field(default_factory=list)
    steer_list: List[float] = field(default_factory=list)
    ref_xlist: List[float] = field(default_factory=list)
    ref_ylist: List[float] = field(default_factory=list)
    sel_idx_list: List[int] = field(default_factory=list)
    bias_list: List[float] = field(default_factory=list)
    ttc_list: List[float] = field(default_factory=list)
    thw_list: List[float] = field(default_factory=list)
    vcl_dis_list: List[float] = field(default_factory=list)
    vcl_u_list: List[float] = field(default_factory=list)
    frame_list: List[int] = field(default_factory=list)
    id_list: List[Any] = field(default_factory=list)
    track_id_list: List[Any] = field(default_factory=list)
    jerk_list: List[float] = field(default_factory=list)
    w_list: List[float] = field(default_factory=list)
    i_beha_list: List[int] = field(default_factory=list)
    ab_times_list: List[int] = field(default_factory=list)
    step_tag_list: List[Any] = field(default_factory=list)
    AV_U_list: List[float] = field(default_factory=list)
    AV_acc_list: List[float] = field(default_factory=list)
    AV_steer_list: List[float] = field(default_factory=list)
    AV_Lane_idx_list: List[int] = field(default_factory=list)
    kde_list: List[int] = field(default_factory=list)

    # --- 字典数据 (关键修复：使用 default_factory) ---
    ego_info: Dict[str, Any] = field(default_factory=dict)
    abnormal_veh_dict: Dict[str, Any] = field(default_factory=dict)
    abnormal_veh_status: Dict[str, Any] = field(default_factory=dict)
    case_info: Dict[str, Any] = field(default_factory=dict)
    lane_dict: Dict[str, Any] = field(default_factory=dict)
    ego_lane_dict:Dict[str, Any] = field(default_factory=dict)
    P_dict: Dict[int, float] = field(default_factory=lambda: {
        1: 0.1, 2: 0.5, 3: 0.2, 4: 0.4, 5: 0.4, 6: 0.6,
        7: 0.1, 8: 0.1, 9: 0.2, 10: 0.2, 11: 0.0, 12: 0.0, 13: 0.1, 14: 0.3
    }) #todo 2从0.5改为0，出错，先排除

    # 1:'加塞',2:'向右超车',3:'连续换道',4:'压线行驶',5:'骑线行驶',
    # 6:'变速行驶',7:'慢车道高速行驶',8:'快车道慢速行驶',9:'快车道停车',10:'急刹车',
    # 11:'车道内倒车',12:'蛇形驾驶',13:'龟速驾驶',14:"不按导向行驶"

    # --- 数值状态 ---
    ego_dis_to_lane: float = 0.0
    ego_lane_idx: int = 0
    ego_lane_id: str = ''
    ego_junc_id: str = ''
    ego_v: float = 0.0
    ego_acc:float = 0.0
    ego_pre_acc:float = 0.0
    ego_TTC:float = 0.0
    ego_jerk:float = 0.0
    ego_steer:float = 0.0 #前轮转角
    ego_wheel:float = 0.0 #方向盘转角


    # --- 对象实例 (关键修复：每个实例独立创建控制器) ---
    # 使用 lambda 确保每次实例化时都创建新的 PID 对象，而不是共享同一个
    controller: Any = field(default_factory=lambda: PID.PIDPathFollower(dt=0.1))

    def __post_init__(self):
        """初始化后自动执行的逻辑"""
        # 设置随机种子 (建议每个实例独立设置，或在全局设置)
        random.seed(self.seed)

        # 这里可以添加其他初始化逻辑
        # 例如：如果 vehicle_id 是外部传入的变量，这里已经自动赋值好了
        if self.vehicle_id:
            print(f"Cosim initialized for vehicle: {self.vehicle_id}")
    def update(self,static_paths,all_pos):
        self.lane_dict=self.get_lane_dict(static_paths)
        self.map_style=self.get_map_str()
        self.ego_info=self.get_ego_info(all_pos)

        self.ego_dis_to_lane = self.ego_info[self.vehicle_id][0].dis_to_lane_end
        self.ego_lane_id = self.ego_info[self.vehicle_id][0].lane_id
        try:
            self.ego_lane_idx = self.get_key_by_value(self.ego_lane_id)
        except:...
        self.ego_junc_id = self.ego_info[self.vehicle_id][0].junction_id
        self.ego_v = self.ego_info[self.vehicle_id][1].u
        self.ego_acc=self.ego_info[self.vehicle_id][1].u_acc
        self.ego_jerk = self.ego_acc-self.ego_pre_acc
        self.ego_pre_acc = self.ego_acc

        self.count_kde(self.ego_acc)
        print("ego TTC", self.ego_TTC, "ego jerk:", self.ego_jerk)

        if len(static_paths.reference_lines)>self.lane_num:
            self.lane_num = len(static_paths.reference_lines)

    def get_lane_dict(self,static_paths):
        lane_dict={}
        for i,item in enumerate(static_paths.reference_lines):
            lane_dict[i+1]=item.lane_ids[0]
        return lane_dict

    def calculate_lead_vehicle_ttc(self,ego_veh,perception_list):
        """
        从感知结果中筛选前车并计算 TTC

        参数:
        perception_list: 感知到的物体列表 (List[PerceptionObj])
        ego_lane_id: 自车当前车道 ID
        ego_dis_to_lane_end: 自车距离车道终点的距离
        ego_speed_u: 自车纵向速度 (对应 moving_info.u)

        返回:
        lead_vehicle: 前车对象 (如果没有则为 None)
        ttc: 计算出的 TTC (限制在 0-100)
        """
        ego_lane_id=''
        ego_dis_to_lane_end=0.0
        ego_speed_u=0.0



        lead_vehicle = None
        min_longitudinal_dist = 100.0

        # 1. 遍历感知列表，筛选同车道且在自车前方的车辆
        for obj in perception_list:

            # 检查车道 ID 是否匹配
            if obj.position.lane_id != self.ego_lane_id:
                continue

            # 检查是否在前方
            # 逻辑：dis_to_lane_end 越小越靠前。
            # 如果 obj 的剩余距离 < 自车的剩余距离，说明 obj 在自车前面
            if obj.position.dis_to_lane_end < self.ego_dis_to_lane:

                # 计算纵向距离 (自车剩余距离 - 前车剩余距离)
                dist = self.ego_dis_to_lane - obj.position.dis_to_lane_end-0.5*(ego_veh.Length+obj.base_info.length)

                # 寻找距离最近的前车
                if 0 < dist < min_longitudinal_dist:
                    min_longitudinal_dist = dist
                    lead_vehicle = obj

        # 2. 如果没有找到前车，返回 None 和最大 TTC (100)
        if lead_vehicle is None:
            return None, 100.0

        # 3. 计算 TTC
        # 获取前车速度 (moving_info.u)
        target_speed_u = lead_vehicle.moving_info.u

        # 计算相对速度 (自车速度 - 前车速度)
        # 注意：这里假设 u 都是沿车道正向的速度
        relative_speed = self.ego_v - target_speed_u

        ttc = 100.0  # 默认最大值

        if relative_speed > 0:
            # 只有当自车比前车快时，才存在碰撞风险，计算 TTC
            ttc = min_longitudinal_dist / relative_speed
        else:
            # 如果前车比自己快，或者速度一样，TTC 视为无穷大（取上限 100）
            ttc = 100.0

        # 4. 限制 TTC 在 0 到 100 之间
        ttc = max(0.0, min(100.0, ttc))

        return lead_vehicle, ttc

    def cal_veh_key_values(self,ego_veh):

        # if veh_percep_info:
        #     veh_percep_list=veh_percep_info.list
        #     if self.ego_junc_id=='':
        #         self.ego_TTC = cosim.calculate_lead_vehicle_ttc(self,ego_veh,veh_percep_list)[1]
        #     else:
        #         self.ego_TTC = cosim.calculate_ttc_2d(self,ego_veh,veh_percep_list)
        self.count_kde(ego_veh.acc)
        ego_jerk=ego_veh.jerk
        print("ego TTC",self.ego_TTC,"ego jerk:",self.ego_jerk)
        ...

    def parse_perception_obj(self,obj_data) -> VehicleState:
        """
        将截图中的嵌套字典/对象解析为扁平化的 VehicleState 类
        假设 obj_data 是类似截图结构的 Python dict
        """
        base_info = obj_data.get('base_info', {})
        moving_info = obj_data.get('moving_info', {})
        position = obj_data.get('position', {}).get('point', {})

        return VehicleState(
            obj_id=obj_data.get('obj_id'),
            x=position.get('x', 0),
            y=position.get('y', 0),
            heading=position.get('phi', 0),  # 假设 phi 是 heading
            u=moving_info.get('u', 0),
            v=moving_info.get('v', 0),
            length=base_info.get('length', 4.5),  # 默认值防错
            width=base_info.get('width', 2.0),
            height=base_info.get('height', 1.5)
        )

    def get_world_velocity(self,vehicle) -> Tuple[float, float]:
        """
        将车身坐标系速度 (u, v) 转换为世界坐标系速度 (vx, vy)
        公式取决于坐标系定义，这里假设标准转换：
        vx = u * cos(h) - v * sin(h)
        vy = u * sin(h) + v * cos(h)
        """
        h = vehicle.phi
        vx = vehicle.u * math.cos(h) - vehicle.v * math.sin(h)
        vy = vehicle.u * math.sin(h) + vehicle.v * math.cos(h)
        return vx, vy

    def calculate_ttc_2d(self,ego, veh_percep_list, max_ttc_threshold: float = 5.0) -> Optional[float]:
        """
        计算自车和目标车的 TTC
        返回: 碰撞时间 (秒)，如果不会碰撞或时间超过阈值则返回 None
        """

        # 1. 获取世界坐标系下的速度
        ego_vx, ego_vy = self.get_world_velocity(ego)


        for obj in veh_percep_list:
            if obj.position.junction_id==ego.junction_id:
                target=obj
                break
            else:target=None

        if target is None:return 100

        target_vx, target_vy = self.get_world_velocity(target)
        # 2. 计算相对速度 (以目标车为参照系，目标车静止)
        # V_rel = V_ego - V_target
        rel_vx = ego_vx - target_vx
        rel_vy = ego_vy - target_vy
        rel_speed = math.sqrt(rel_vx ** 2 + rel_vy ** 2)

        # 如果相对速度几乎为 0，不会碰撞（或已碰撞）
        if rel_speed < 0.1:
            return None

        # 3. 计算相对位置 (目标车相对于自车的位置)
        # 注意：为了计算方便，我们通常计算 自车相对于目标车 的位置向量
        # P_rel = P_target - P_ego
        dx = target.x - ego.x
        dy = target.y - ego.y

        # 4. 核心算法：射线与膨胀矩形的交点
        # 我们将目标车视为一个矩形，其长宽分别加上自车的长宽（保守估计碰撞体积）
        # 目标车矩形中心在 (0, 0) (在相对坐标系下)，但因为有航向角，这是一个 OBB (有向包围盒)
        # 为了简化计算，这里使用一种工程上常用的近似：
        # 将两车都投影到相对速度方向上，或者使用分离轴定理 (SAT) 的动态版本。

        # --- 简化版算法 (适用于大多数直行/大角度交叉场景) ---
        # 这种方法计算的是：如果两车保持当前航向直线行驶，车头到达“潜在碰撞点”的时间差

        # 更精确的做法是求解 t，使得 Ego(t) 和 Target(t) 的矩形重叠。
        # 这里提供一个基于 "Distance / Relative_Speed_projection" 的估算，
        # 但这在交叉口（横向穿过）时往往不准确。

        # --- 推荐做法：基于相对运动的矩形碰撞检测 (Ray Casting against OBB) ---
        # 由于手写完整的 OBB 射线检测代码较长，这里提供一个逻辑框架：

        # 步骤 A: 将相对速度向量转换到目标车的车身坐标系下
        # 这样目标车就变成了一个轴对齐的矩形 (AABB)，方便计算
        angle_diff = -target.heading
        rel_v_local_x = rel_vx * math.cos(angle_diff) - rel_vy * math.sin(angle_diff)
        rel_v_local_y = rel_vx * math.sin(angle_diff) + rel_vy * math.cos(angle_diff)

        # 步骤 B: 将相对位置向量转换到目标车的车身坐标系下
        rel_p_local_x = dx * math.cos(angle_diff) - dy * math.sin(angle_diff)
        rel_p_local_y = dx * math.sin(angle_diff) + dy * math.cos(angle_diff)

        # 步骤 C: 定义“膨胀后”的目标车矩形边界 (Target Box + Ego Box)
        # 半长和半宽
        half_l = (target.length + ego.length) / 2.0
        half_w = (target.width + ego.width) / 2.0

        # 步骤 D: 计算射线 (起点: rel_p_local, 方向: rel_v_local) 与 矩形 (-half_l, -half_w) 到 (half_l, half_w) 的交点
        # 这是一个标准的 2D 射线 - AABB 相交问题 (Slab Method)

        t_min = 0.0
        t_max = float('inf')

        # X 轴 (纵向) 检测
        if abs(rel_v_local_x) < 1e-6:
            # 射线平行于 X 轴
            if rel_p_local_x < -half_l or rel_p_local_x > half_l:
                return None  # 永远不会撞上
        else:
            t1 = (-half_l - rel_p_local_x) / rel_v_local_x
            t2 = (half_l - rel_p_local_x) / rel_v_local_x
            t_min = max(t_min, min(t1, t2))
            t_max = min(t_max, max(t1, t2))

        # Y 轴 (横向) 检测
        if abs(rel_v_local_y) < 1e-6:
            if rel_p_local_y < -half_w or rel_p_local_y > half_w:
                return None
        else:
            t1 = (-half_w - rel_p_local_y) / rel_v_local_y
            t2 = (half_w - rel_p_local_y) / rel_v_local_y
            t_min = max(t_min, min(t1, t2))
            t_max = min(t_max, max(t1, t2))

        # 如果 t_min > t_max 或者 t_max < 0，说明没有碰撞或碰撞发生在过去
        if t_min > t_max or t_max < 0:
            return None

        # t_min 是进入矩形的时间，即 TTC
        ttc = t_min

        if 0 < ttc < max_ttc_threshold:
            return ttc
        else:
            return None

    def save_traj_info_tocsv(self,track_id):


        traj_csv_dict = {
            "id":self.id_list,
            "frame":self.frame_list,
            "track_id": self.track_id_list,
            "x": self.x_list,
            "y": self.y_list,
            "phi": self.phi_list,
            "u": self.u_list,
            "acc": self.acc_list,
            "steer":self.steer_list,
            "lane_Idx": self.idx_list,
            "sel_Idx":self.sel_idx_list,
            "ref_x":self.ref_xlist,
            "ref_y":self.ref_ylist,
            "bias": self.bias_list,
            "ttc": self.ttc_list,
            "thw": self.thw_list,
            "vcl_dis": self.vcl_dis_list,
            "vcl_u": self.vcl_u_list,
            "i_beha":self.i_beha_list,
            "step_tag":self.step_tag_list,
            "ab_times":self.ab_times_list,
            "AV_u":self.AV_U_list,
            "AV_acc":self.AV_acc_list,
            "AV_steer":self.AV_steer_list,
            "AV_Lane_idx":self.AV_Lane_idx_list,
            "jerk": self.jerk_list,
            "w": self.w_list,


        }
        df = pd.DataFrame(traj_csv_dict)
        file_name = 'veh-'+str(datetime.date.today())
        folder_path = "./projects/data/paper_conf/normal_beha"  # 替换为你的文件夹路径
        keyword = 'normal'
        keywords = [keyword]  # 替换为你的关键词列表
        file_extension = ".csv"  # 需要匹配的文件后缀
        str_ = ['a', 'b', 'c', 'd', 'e']
        test=True

        file_num = len([
            f for f in os.listdir(folder_path)
            if f.endswith(file_extension) and any('-'+keyword in f for keyword in keywords)
        ])

        if test:
            header_bool = False
            if track_id==0:
                header_bool=True
            df.to_csv(os.path.join(folder_path, str(file_name) + f"-{keyword}.csv"),mode='a',header=header_bool, index=False,
                  encoding="utf-8")
        else:
            df.to_csv(os.path.join(folder_path, str(file_name) + f"-{keyword}{file_num + 1}.csv"), index=False,
                      encoding="utf-8")
        print("CSV 文件已保存：data.csv")
        self.list_clear()

    def save_data_plot(self,
    output_dir: str = "./projects/data/thesis/ch6",
                       task_id:str='0',
    save_flag: bool = True,
    suffix: str = "-data.csv"
    ) -> Optional[str]:

        data_dict = {
            "id":self.id_list,
            "frame":self.frame_list,
            "track_id":self.track_id_list,
            "x": self.x_list,
            "y": self.y_list,
            "phi": self.phi_list,
            "u": self.u_list,
            "acc": self.acc_list,
            "steer":self.steer_list,
            "lane_Idx": self.idx_list,
            "sel_Idx":self.sel_idx_list,
            "ref_x":self.ref_xlist,
            "ref_y":self.ref_ylist,
            "dis": self.vcl_dis_list,
            "leader_u": self.vcl_u_list,
            "TTC": self.ttc_list,
            "KDE": self.kde_list,
            "jerk":self.jerk_list,
            "i_beha": self.i_beha_list,
            "ab_times": self.ab_times_list



        }

        # 2. 创建 DataFrame
        df = pd.DataFrame(data_dict)

        # 3. 构建完整文件路径
        file_name = datetime.datetime.now().strftime("%Y%m%d%H%M")
        full_filename = f"{str(file_name)}-{task_id}{suffix}"
        file_path = os.path.join(output_dir, full_filename)

        # 4. 保存为 CSV
        df.to_csv(file_path, index=False, encoding="utf-8")

        print(f"CSV 文件已保存：{file_path}")
        self.list_clear()
        return file_path

    def list_clear(self):
        self.idx_list.clear()
        self.u_list.clear()
        self.acc_list.clear()
        self.steer_list.clear()
        self.y_list.clear()
        self.phi_list.clear()
        self.x_list.clear()
        self.frame_list.clear()
        self.id_list.clear()
        self.sel_idx_list.clear()
        self.ref_xlist.clear()
        self.ref_ylist.clear()
        self.bias_list.clear()
        self.thw_list.clear()
        self.ttc_list.clear()
        self.vcl_dis_list.clear()
        self.vcl_u_list.clear()
        self.track_id_list.clear()
        self.i_beha_list.clear()
        self.step_tag_list.clear()
        self.ab_times_list.clear()
        self.AV_U_list.clear()
        self.AV_acc_list.clear()
        self.AV_steer_list.clear()
        self.AV_Lane_idx_list.clear()
        self.jerk_list.clear()
        self.w_list.clear()
        self.kde_list.clear()


    def save_npc_info(self):#保存千行默认模型的车辆轨迹
        ...

    def save_idmMobil_info(self):#保存IDM+MOBIL模型的车辆轨迹
        ...

    def count_kde(self,acc):#统计关键减速事件数

        # acc=round(ctrl_value[0],4)
        if acc<-3.0 and self.count_bool:
            self.kde+=1
            self.count_bool=False
        if acc>0:self.count_bool=True

        # kde_dict=dict(id=veh_dict['id'],kde=self.kde)
        

    def save_veh_info(self,veh_info,ctrl_value,veh_dict,i):

        pos_info=veh_info[0]
        mov_info=veh_info[1]
        self.id_list.append(veh_dict['id'])
        self.frame_list.append(i)  #记录帧数，可得仿真时间
        self.track_id_list.append(veh_dict['track_id'])
        self.x_list.append(round(pos_info.point.x,4))
        self.y_list.append(round(pos_info.point.y,4))
        self.phi_list.append(round(pos_info.phi,4))
        self.u_list.append(round(mov_info.u,4))
        self.acc_list.append(round(ctrl_value[0],4))
        self.steer_list.append(round(ctrl_value[1],4))
        self.sel_idx_list.append(veh_dict['sel_idx'])
        self.ref_xlist.append(round(veh_dict['ref_x'],4))
        self.ref_ylist.append(round(veh_dict['ref_y'],4))
        self.bias_list.append(round(veh_dict['bias'],4))
        self.ttc_list.append(round(veh_dict['ttc'], 4))
        self.thw_list.append(round(veh_dict['thw'], 4))
        self.vcl_dis_list.append(round(veh_dict['vcl_dis'], 4))
        self.vcl_u_list.append(round(veh_dict['vcl_u'], 4))
        self.kde_list.append(veh_dict['kde'])
        self.jerk_list.append(round(veh_dict['jerk'], 4))


        try:
            self.idx_list.append(int(self.get_key_by_value(pos_info.lane_id)))
        except:
            self.idx_list.append(0)

        if self.test_type=='ablation_vs':
            # self.jerk_list.append(round(veh_dict['jerk'],4))
            self.w_list.append(round(veh_dict['w'],4))

            value_list=[self.i_beha_list,self.step_tag_list,self.ab_times_list,self.AV_U_list,self.AV_acc_list,self.AV_steer_list,self.AV_Lane_idx_list]
            for item in value_list:
                item.append(0.)


        elif self.test_type=='abnormal_vs':
            self.i_beha_list.append(round(veh_dict['i_beha'],4))
            self.step_tag_list.append(round(veh_dict['step_tag'],4))
            self.ab_times_list.append(round(veh_dict['ab_times'],4))

            value_list = [ self.w_list, self.AV_U_list, self.AV_acc_list,
                          self.AV_steer_list, self.AV_Lane_idx_list]
            for item in value_list:
                item.append(0.)


        elif self.test_type=='success_rate_vs':
            self.i_beha_list.append(round(veh_dict['i_beha'],4))
            self.step_tag_list.append(round(veh_dict['step_tag'],4))
            self.ab_times_list.append(round(veh_dict['ab_times'],4))
            self.AV_U_list.append(round(veh_dict['AV_U'],4))
            self.AV_acc_list.append(round(veh_dict['AV_acc'],4))
            self.AV_steer_list.append(round(veh_dict['AV_steer'],4))
            # self.AV_sel_idx_list.append(round(veh_dict['bias'],4))
            self.AV_Lane_idx_list.append(round(veh_dict['AV_Lane_idx'],4))
        #所有的列表都要赋值，可以赋值0

            # self.jerk_list.append(0.)
            self.w_list.append(0.)
        else:
            value_list = [self.w_list,self.i_beha_list, self.step_tag_list, self.ab_times_list, self.AV_U_list, self.AV_acc_list,
                          self.AV_steer_list, self.AV_Lane_idx_list]
            for item in value_list:
                item.append(0.)



    def get_ego_info(self,all_vehs_pos):
        print(self.vehicle_id,len(all_vehs_pos))
        return list(filter(lambda d: list(d.keys())[0] == self.vehicle_id, all_vehs_pos))[0]


    def sampler_behavior(self):#被测车采样异常行为
        #根据被测车的车速选择异常行为集
        beha_id_list = []
        for i, v in self.P_dict.items():
            if v > 0 and random.random() < v:  # 为每个行为独立采样
                beha_id_list.append(i)
                print(f'行为采样概率：{v}，采样行为：{abnormal_behv_str[i]}')
        beha_id_list_ = sorted(beha_id_list, key=lambda i: self.P_dict[i], reverse=True)
        return beha_id_list_

    def ctrl_abnormal_veh(self,all_pos):
        if not self.abnormal_veh_status:
            # self.get_ego_info(all_pos)
            beha_id_list = self.sampler_behavior()  # and False #采样异常行为
            if beha_id_list and self.ego_position_type == 'lane':
                for i in beha_id_list:
                    print(f'发生异常行为：{abnormal_behv_str[i]}')

                # self.case_info = self.construct_case(beha_id_list)  # todo 制造异常行为场景,单个异常行为

                abnormal_veh_dict = self.abnormal_veh_dict = self.find_abnormal_veh(beha_id_list, all_pos)
                print(f'发生异常行为的车辆为：{abnormal_veh_dict}')
                if abnormal_veh_dict:  # todo 有新的异常行为类型发生，该类异常行为概率降一半,新的异常行为种类放入发生异常行为列表
                    i_list = list(abnormal_veh_dict.values())
                    new_i_list = [i for i in i_list if i not in self.happended_beha_list]

                    if self.all_beha_happen:
                        for i in i_list:
                            self.P_dict[i] = self.P_dict[i] / 2
                    if new_i_list:
                        self.happended_beha_list = self.happended_beha_list + new_i_list

                if beha_id_list[0] == 1:
                    leader = self.get_case_leader_info()
                    if leader:
                        # if leader.id not in self.vehicle_id_list_new: self.abnormal_veh_list.append(leader.id)
                        self.leader_id = list(leader.keys())[0]

            elif self.abnormal_veh_dict:
                abnormal_veh_dict = self.abnormal_veh_dict
            else:
                abnormal_veh_dict = {}
                print('未发生异常行为')
            return abnormal_veh_dict
        else:
            # print('case_info:', self.case_info)
            return self.abnormal_veh_dict


    def find_abnormal_veh(self,beha_id_list,all_vehs_pos):#寻找异常行为被控车
        abnormal_veh_dict={}
        candi_vehs=self.get_ctrl_vehs(all_vehs_pos,6)
        veh_list=[veh for veh in candi_vehs if veh !=self.vehicle_id]   #self.vehicle_id_list_new
        print(f'候选车辆数: {len(veh_list)}, 候选: {veh_list[:5]}')
        for i in beha_id_list:
            veh=[veh for veh in veh_list if self.judge_condition(i,veh )] #candi_vehs,self.vehicle_id_list_new
            print(f'  行为{i}({abnormal_behv_str.get(i, "?")}) 匹配车辆: {len(veh)}')
            if veh:
                print('发生异常行为的车辆是：',veh[0])
                if not abnormal_veh_dict:
                    abnormal_veh_dict[veh[0]]=i
                else:
                    if veh[0] in abnormal_veh_dict:
                        #如果异常行为车的发生概率小于发生的其他异常行为类型的概率，则发生概率大的异常行为
                        if self.P_dict[i]>self.P_dict[abnormal_veh_dict[veh[0]]]:
                            abnormal_veh_dict[veh[0]] = i
                    else:
                        abnormal_veh_dict[veh[0]] = i
        return abnormal_veh_dict

    def get_key_by_value(self,value):
        res = [k for k, v in self.lane_dict.items() if v == value]
        if len(res) == 0:
            res = [k for k, v in self.ego_lane_dict.items() if v == value]
        return res[0]

    def get_map_str(self):
        if list(self.lane_dict.values())[0].split('_')[0][:2]=="sg":
            return 0
        else:return 1

    def judge_condition(self,i,veh_id):#异常行为触发条件
        '''
        case1:加塞：cutin
        case2:右侧超车：overtake
        '''
        condition1, condition2,condition3,conditon4 = False, False,False,False
        try:
            veh_info = list(filter(lambda d: list(d.keys())[0] == veh_id, self.allvehs_info))[0]
        except:return False
        # ego_dis_to_lane = self.ego_info[self.vehicle_id][0].dis_to_lane_end
        # ego_lane_id = self.ego_info[self.vehicle_id][0].lane_id
        # ego_lane_idx = self.get_key_by_value(ego_lane_id)

        ego_v = self.ego_info[self.vehicle_id][1].u

        veh_lane_id = veh_info[veh_id][0].lane_id
        if veh_lane_id == '' or self.ego_lane_id == '':return False
        try:
            veh_lane_idx=self.get_key_by_value(veh_lane_id)
        except:
            return False  # 车道不在字典中，跳过
        veh_v=veh_info[veh_id][1].u
        veh_dis_to_end=veh_info[veh_id][0].dis_to_lane_end
        veh_Length = veh_info[veh_id][2].base_info.length
        veh_dis_to_lane=veh_info[veh_id][0].dis_to_lane_end
        leader_list = [veh for veh in self.allvehs_info if list(veh.values())[0][0].lane_id == self.ego_lane_id and 0>list(veh.values())[0][0].dis_to_lane_end - self.ego_dis_to_lane > -30]
        rleader_list = [veh for veh in self.allvehs_info if list(veh.values())[0][0].lane_id and list(veh.values())[0][0].lane_id == self.lane_dict[min(veh_lane_idx+1,self.lane_num)]
                       and 0 > list(veh.values())[0][0].dis_to_lane_end - veh_dis_to_lane > -30]
        veh_point = veh_info[veh_id][0].point
        ego_point = self.ego_info[self.vehicle_id][0].point
        ego_phi = self.ego_info[self.vehicle_id][0].phi
        fpoint_ = world_to_self_car(veh_point.x, veh_point.y, ego_point.x, ego_point.y, ego_phi)

        ego_veh_real_dis = abs(fpoint_[0]) - 0.5 * (self.ego_info[self.vehicle_id][2].base_info.length - veh_info[veh_id][2].base_info.length)


        t_THD_define=2
        d_threshold = (veh_v if veh_dis_to_lane > self.ego_dis_to_lane else ego_v) * t_THD_define   #veh车在ego后方,否则在ego前方
        d_threshold_limit=np.clip(d_threshold,25,40)
        if leader_list:
            leader = leader_list[max(range(len(leader_list)), key=lambda idx: list(leader_list[idx].values())[0][0].dis_to_lane_end)]
            leader_dis_to_lane = list(leader.values())[0][0].dis_to_lane_end
            leader_Length=list(leader.values())[0][2].base_info.length
            leader_u=list(leader.values())[0][1].u
        else:leader_dis_to_lane,leader_Length,leader_u=self.ego_dis_to_lane-100,5,30

        if rleader_list:
            rleader = rleader_list[
                max(range(len(rleader_list)), key=lambda idx: list(rleader_list[idx].values())[0][0].dis_to_lane_end)]
            rleader_dis_to_link = list(rleader.values())[0][0].dis_to_lane_end
            rleader_Length = list(rleader.values())[0][2].base_info.length
            rleader_u = list(rleader.values())[0][1].u
        else:rleader_dis_to_link,rleader_Length,rleader_u=veh_dis_to_lane-100,5,30
        ego_leader_real_dis = self.ego_dis_to_lane - leader_dis_to_lane - 0.5 * (leader_Length + self.ego_info[self.vehicle_id][2].base_info.length)
        veh_eleader_real_dis = veh_dis_to_lane - leader_dis_to_lane - 0.5 * (leader_Length + veh_Length)
        veh_rleader_real_dis= veh_dis_to_lane - rleader_dis_to_link - 0.5 * (rleader_Length + veh_Length)
        low_dis=10

        if i==1:#加塞
            if ego_leader_real_dis>3:condition1 = True
            if 0<np.sign(fpoint_[0])*ego_veh_real_dis < veh_Length: condition2 = True      #ego_leader_real_dis:测试车和前车的实际车距，veh_Length:待控车车长
            if abs(int(veh_lane_idx)-int(self.ego_lane_idx))==1:condition3=True
            if condition1 and condition2 and condition3:return True
        elif i==2:#右侧超车
            if ego_leader_real_dis>15:condition1 = True
            if 0<np.sign(-fpoint_[0] )*ego_veh_real_dis<d_threshold_limit:condition2=True
            if int(veh_lane_idx)==int(self.ego_lane_idx) and int(veh_lane_idx)<3:condition3=True    #todo 有报错:out of range
            if veh_rleader_real_dis>2*d_threshold_limit:condition4=True
            else:condition4=False
            if condition1 and condition2 and condition3 and condition4:
                return True
        elif i==3:#连续换道
            if low_dis<np.sign(fpoint_[0])*ego_veh_real_dis < d_threshold_limit:condition1=True
            if ego_v-veh_v>2:condition2=True
            if veh_eleader_real_dis>max(veh_v-leader_u,0)*t_THD_define:condition3=True    #和邻道前车ttc判断
            if condition1 and condition3:
                print('连续换道车id:',list(veh_info.keys())[0])
                return True
        elif i==4:#压线行驶
            if low_dis<np.sign(fpoint_[0])*ego_veh_real_dis < d_threshold_limit:condition1=True
            if abs(int(veh_lane_idx) - int(self.ego_lane_idx))<2:condition2=True
            if condition1 and condition2 :
                print('压线车id:',list(veh_info.keys())[0])
                return True
        elif i==5:#骑线行驶
            if low_dis<np.sign(fpoint_[0])*ego_veh_real_dis < d_threshold_limit:condition1=True
            if abs(int(veh_lane_idx) - int(self.ego_lane_idx))<=1: condition2 = True
            if condition1 and condition2:
                print('骑线车id:',list(veh_info.keys())[0])
                return True
        elif i==6:#变速行驶
            if low_dis<np.sign(fpoint_[0])*ego_veh_real_dis < d_threshold_limit:condition1=True
            if abs(int(veh_lane_idx)-int(self.ego_lane_idx))<2: condition2 = True
            if condition1 and condition2 :
                print('变速车id:',list(veh_info.keys())[0])
                return True
        elif i==7:#慢车道高速行驶
            if 0<np.sign(-fpoint_[0])*ego_veh_real_dis < d_threshold_limit:condition1=True
            if int(veh_lane_idx) - int(self.ego_lane_idx)==1 and int(veh_lane_idx)==3: condition2 = True
            if condition1 and condition2:
                print('慢车道高速车id:',list(veh_info.keys())[0])
                return True
        elif i==8:#快车道慢速行驶
            if low_dis<np.sign(fpoint_[0])*ego_veh_real_dis < d_threshold_limit:condition1=True
            if int(veh_lane_idx) - int(self.ego_lane_idx)==1: condition2 = True
            if condition1 and condition2 :
                print('快车道慢速车id:',list(veh_info.keys())[0])
                return True
        elif i==9:#快车道停车
            if low_dis<np.sign(fpoint_[0])*ego_veh_real_dis < d_threshold_limit:condition1=True
            if int(veh_lane_idx) - int(self.ego_lane_idx)==1: condition2 = True
            if condition1 and condition2 :
                print('快车道停车id:',list(veh_info.keys())[0])
                return True
        elif i==10:#急刹车
            if low_dis<np.sign(fpoint_[0])*ego_veh_real_dis < d_threshold_limit:condition1=True
            if abs(int(veh_lane_idx) - int(self.ego_lane_idx))<2: condition2 = True
            if veh_v > 4: condition3 = True
            if condition1 and condition2 and condition3:
                print('急刹车id:',list(veh_info.keys())[0])
                return True
        elif i==14:#不按导向行驶
            if 0<np.sign(fpoint_[0])*ego_veh_real_dis < d_threshold_limit:condition1=True
            try:
                if abs(int(veh_lane_idx) - int(self.ego_lane_idx))<2: condition2 = True
            except:condition2 = False
            if veh_dis_to_end < 50: condition3 = True
            if condition1 and condition2 and condition3:
                print('不按导向id:',list(veh_info.keys())[0])
                return True

        else:
            return False

    def get_case_leader_info(self):

        leader_list = [veh for veh in self.allvehs_info if
                       list(veh.values())[0][0].lane_id == self.ego_lane_id and 0 > list(veh.values())[0][0].dis_to_lane_end - self.ego_dis_to_lane > -40 and list(veh.keys())[0] !=self.vehicle_id]
        if leader_list:
            return leader_list[
                max(range(len(leader_list)), key=lambda idx: list(leader_list[idx].values())[0][0].dis_to_lane_end)]
            # try:
            #     return leader_list[max(range(len(leader_list)), key=lambda idx: list(leader_list[idx].values())[0][0].dis_to_lane_end)]
            # except:
            #     return {}
        else: return {}


    def get_ctrl_vehs(self,all_vehs_pos: list,ctr_vnum=1):

        def get_manha_dis(val1: dict, val2: dict):  # 转成自车坐标系计算曼哈顿距离
            val1_x=list(val1.values())[0][0].point.x
            val1_y=list(val1.values())[0][0].point.y
            val2_x = list(val2.values())[0][0].point.x
            val2_y = list(val2.values())[0][0].point.y
            val2_phi=list(val2.values())[0][0].phi
            new_x, new_y = world_to_self_car(val1_x, val1_y, val2_x, val2_y, val2_phi)[:2]
            return (abs(new_x) + abs(new_y))
        if self.vehicle_id in [list(item.keys())[0] for item in all_vehs_pos]:print(f"{self.vehicle_id} 在列表中")
        else:print(f"{self.vehicle_id} 不在列表中")
        key_veh =list(filter(lambda d: all(k == self.vehicle_id for k,v in d.items()), all_vehs_pos))[0]

        dis_define = 100
        if self.ctrl_npc:
            vehs_all = [item for item in all_vehs_pos if
                        get_manha_dis(item, key_veh) < dis_define ]

        else:
            vehs_all = [item for item in all_vehs_pos if get_manha_dis(item, key_veh) < dis_define and list(item.keys())[0][0]!='n' ]

        def _get_nearest_vehs(vehs, num=9):
            return sorted(vehs, key=lambda item: math.sqrt((list(item.values())[0][0].point.x - list(key_veh.values())[0][0].point.x) ** 2 +
                                                           (list(item.values())[0][0].point.y - list(key_veh.values())[0][0].point.y) ** 2))[:min(len(vehs), num)]

        if ctr_vnum==1:ctr_vnum=self.ctrl_vnum
        vehs_nearest = _get_nearest_vehs(vehs_all, ctr_vnum)
        vehs_id_nearest = [list(item.keys())[0] for item in vehs_nearest]

        return vehs_id_nearest

    def abnormal_beha_info(self,veh,abnormal_veh_dict):
        if veh.id in abnormal_veh_dict and self.abnormal_veh_status == {}:
            self.i_beha = i_beha = abnormal_veh_dict[veh.id]  # 即将发生的异常行为
            self.update_abnormal_veh_status(veh.id, i_beha, {'beha_done': False, 'beha_stop': False})
        elif self.abnormal_veh_status and veh.id == self.abnormal_veh_status['veh_id']:
            self.i_beha = self.abnormal_veh_status['i_beha']
        else:
            self.i_beha = 0

        is_ego_leader = veh.id == self.leader_id
        self.case_info['is_ego_leader'] = is_ego_leader

    def update_abnormal_veh_status(self,veh_id,i_beha,beha_status):#更新异常行为车状态，如果异常行为未完成，继续执行5s,
        self.abnormal_veh_status={'veh_id':veh_id,'i_beha':i_beha,'beha_status':beha_status}

    def check_done(self,veh_values,veh,abnormal_veh_dict):
        status, done, stop = self.check_abnormal_status(veh_values)
        if veh.id in list(abnormal_veh_dict.keys()):
            if done or stop:
                self.abnormal_veh_status = {}
                self.abnormal_veh_dict = {}
                self.i_beha = 0
                self.leader_id = ''

    def check_abnormal_status(self,veh_values):
        if veh_values['abnormal_status']:
            status = veh_values['abnormal_status']['status']
            done = veh_values['abnormal_status']['beha_done']
            stop = veh_values['abnormal_status']['beha_stop']

        else:
            status, done, stop = 0, False, False
        return status,done,stop

    def get_leader(self,veh_list):

        ego_point = self.ego_info[self.vehicle_id][0].point
        ego_phi = self.ego_info[self.vehicle_id][0].phi
        ego_lane_id=self.ego_info[self.vehicle_id][0].lane_id
        ego_lane_dis=self.ego_info[self.vehicle_id][0].dis_to_lane_end
        for item in veh_list:
            if item == self.vehicle_id:continue
            veh_info = list(filter(lambda d: list(d.keys())[0] == item, self.allvehs_info))[0]
            veh_point = veh_info[item][0].point
            fpoint_ = world_to_self_car(veh_point.x, veh_point.y, ego_point.x, ego_point.y, ego_phi)
            if veh_info[item][0].lane_id==ego_lane_id and fpoint_[0]>0:return item
            # if fpoint_[0]>0:return item
            else:continue
        return ''


    def trigger_qifa(self,i_beha):
        #获得前车信息
        condition1, condition2, condition3, conditon4 = False, False, False, False
        veh_id=self.key_ab_veh_id
        veh_info = list(filter(lambda d: list(d.keys())[0] == self.key_ab_veh_id, self.allvehs_info))[0]
        ego_v = self.ego_info[self.vehicle_id][1].u

        veh_lane_id = veh_info[veh_id][0].lane_id
        # print("异常车id:",self.key_ab_veh_id,"lane_id:",veh_lane_id)
        veh_lane_idx = self.get_key_by_value(veh_lane_id)
        veh_v = veh_info[veh_id][1].u

        veh_point = veh_info[veh_id][0].point
        ego_point = self.ego_info[self.vehicle_id][0].point
        ego_phi = self.ego_info[self.vehicle_id][0].phi
        fpoint_ = world_to_self_car(veh_point.x, veh_point.y, ego_point.x, ego_point.y, ego_phi)

        ego_veh_real_dis = abs(fpoint_[0]) - 0.5 * (
                    self.ego_info[self.vehicle_id][2].base_info.length - veh_info[veh_id][2].base_info.length)

        if 10 < np.sign(fpoint_[0]) * ego_veh_real_dis < 30: condition1 = True
        res=False
        if i_beha==1:#加塞
            if abs(int(veh_lane_idx) - int(self.ego_lane_idx)) == 1: condition2 = True
            if ego_v < 4: condition3 = True
            if condition1 and condition2 and condition3:
                print('加塞id:', list(veh_info.keys())[0])
                res= True
        elif i_beha==6:#变速行驶
            if abs(int(veh_lane_idx) - int(self.ego_lane_idx)) < 2: condition2 = True
            if condition1 and condition2 :
                print('变速行驶id:', list(veh_info.keys())[0])
                res= True
        elif i_beha==7:#慢车道高速行驶
            if int(veh_lane_idx)  == 3: condition2 = True
            if condition1 and condition2 :
                print('慢车道高速行驶id:', list(veh_info.keys())[0])
                res= True
        elif i_beha==9:#快车道停车
            if int(veh_lane_idx)  == 1: condition2 = True
            if condition1 and condition2:
                print('快车道行驶id:', list(veh_info.keys())[0])
                res= True

        elif i_beha==10:#急刹车
            # if 10<np.sign(fpoint_[0])*ego_veh_real_dis < 30:condition1=True
            if abs(int(veh_lane_idx) - int(self.ego_lane_idx))<2: condition2 = True
            if veh_v > 4: condition3 = True
            if condition1 and condition2 and condition3:
                print('急刹车id:',list(veh_info.keys())[0])
                res= True
        else:res= False
        return res


    def action_qifa(self,veh,static_paths):

        ctrl_value=[0.,0.]
        sel_idx=0
        i_beha=veh.i_beha
        if i_beha==1:#加塞
            target_v = 4.
            tti=veh.lane_idx-self.ego_lane_idx
            sel_idx = self.get_sel_idx(veh, tti) #
            static_path = static_paths.reference_lines[sel_idx - 1]
            ctrl_value = self.pid_ctrl(veh, static_path, target_v)
        if i_beha==6:#变速行驶

            values=[8.,15.]
            index = int(self.t_total / 20) % len(values)
            target_v = values[index]
            sel_idx = self.get_sel_idx(veh, 0)
            static_path = static_paths.reference_lines[sel_idx - 1]
            ctrl_value = self.pid_ctrl(veh, static_path, target_v)
        if i_beha==7:#慢车道高速
            target_v = 15.
            sel_idx = self.get_sel_idx(veh, 0)
            static_path = static_paths.reference_lines[sel_idx - 1]
            ctrl_value = self.pid_ctrl(veh, static_path, target_v)

        if i_beha==8:#快车道慢速
            target_v = 7.
            sel_idx = self.get_sel_idx(veh, 0)
            static_path = static_paths.reference_lines[sel_idx - 1]
            ctrl_value = self.pid_ctrl(veh, static_path, target_v)
        if i_beha==9:#快车道停车
            target_v = 0.
            sel_idx = self.get_sel_idx(veh, 0)
            static_path = static_paths.reference_lines[sel_idx - 1]
            ctrl_value = self.pid_ctrl(veh, static_path, target_v)
        elif i_beha==10:#急刹车
            target_v = 0.
            sel_idx = self.get_sel_idx(veh, 0)
            static_path = static_paths.reference_lines[sel_idx - 1]
            ctrl_value = self.pid_ctrl(veh,static_path, target_v)


        self.t_total -= 1
        if self.t_total == 0:
            self.qifa_done = True
            self.qifa_trigged=False
            self.t_total=80

        print('启发选择路径：', sel_idx,'总时间倒计时：',self.t_total)
        print('启发控制量:', ctrl_value)
        return ctrl_value

    def sampler_beha_for_qifa(self):
        beha_id_list = []
        r = random.random()
        # P_dict={2: 0.1, 4: 0.3, 10: 0.2, }
        P_dict = {1: 0.1,  6: 0.5, 7: 0.6, 8: 0.7, 9: 0.8, 10: 0.2,
                }#加塞，变速，慢车道高速，快车道慢速，快车道停车，急刹车
        for i, v in P_dict.items():
            if r < P_dict[i]:
                beha_id_list.append(i)
                print(f'采样概率：{r}，行为采样概率：{P_dict[i]}，采样行为：{abnormal_behv_str[i]}')
        beha_id_list_ = sorted(beha_id_list, key=lambda i: P_dict[i], reverse=True)
        return beha_id_list_



    def get_sel_idx(self,veh,tti):
        if tti == 0:
            sel_idx = veh.lane_idx
        else:
            if self.sel_idx == 0:
                sel_idx = self.sel_idx = veh.lane_idx - tti
            else:
                if self.sel_idx == veh.lane_idx:#换道成功
                    self.sel_idx = 0
                    sel_idx = veh.lane_idx
                else:
                    sel_idx = self.sel_idx
        return sel_idx

    def pid_ctrl(self,veh,static_path, target_v, y_bias=0.0):
        points = static_path.points
        points_l = self.interpolate_points((points[0].x, points[0].y), (points[1].x, points[1].y))
        spn = 10
        ref_point = [points_l[spn][0], points_l[spn][1]]
        w=abs(veh.phi - veh.phi_last)
        self.controller.update_values(0, 0, 0, veh.u, veh.v, w)
        ref_point_ = world_to_self_car(ref_point[0], ref_point[1], veh.x, veh.y, veh.phi)
        ref_point_[1] = ref_point_[1] + y_bias
        ref_point_[2] = (veh.lane_rad - veh.phi + math.pi) % (2 * math.pi) - math.pi
        ref_point_ = np.append(ref_point_, target_v)
        print('ref_old:', ref_point, 'ref_new:', ref_point_)
        ctrl_value = self.controller.follow_path(ref_point_)
        ctrl_value = np.array(ctrl_value)
        ctrl_value[0] = np.clip(ctrl_value[0], -7.0, 2.0)
        if abs(ref_point_[1]) > 1:
            ctrl_value[1] = np.clip(ctrl_value[1], -0.1, 0.1)
        else:
            ctrl_value[1] = np.clip(ctrl_value[1], -0.01, 0.01)
        print('ctrl_value:', ctrl_value)
        return ctrl_value


    def interpolate_points(self,p1, p2, interval=0.5):
        """
        在两点之间按固定间隔插值
        :param p1: 起点，形如(x1, y1)
        :param p2: 终点，形如(x2, y2)
        :param interval: 插值间距（单位：米）
        :return: 插值得到的点列表（包含起点和终点）
        """

        p1 = np.array(p1)
        p2 = np.array(p2)
        vec = p2 - p1
        dist = np.linalg.norm(vec)
        if dist == 0:
            return [tuple(p1)]

        num_points = int(np.floor(dist / interval))
        unit_vec = vec / dist
        points = [tuple(p1 + i * interval * unit_vec) for i in range(num_points + 1)]

        # 如果终点不在最后一个插值点中，添加终点
        if not np.allclose(points[-1], p2):
            points.append(tuple(p2))

        return points

def calc_vehicle_min_distance_simple(
        x1, y1, phi1, L1, W1,
        x2, y2, phi2, L2, W2
):
    """
    简化版：计算两车（双圆模型）最短距离

    返回:
        float: 最短距离（负值表示碰撞）
    """
    # 圆参数
    r1, r2 = W1 / 2.0, W2 / 2.0
    offset1, offset2 = L1 / 4.0, L2 / 4.0

    # 车辆 1 的两个圆心
    c1_front = (x1 + offset1 * math.cos(phi1), y1 + offset1 * math.sin(phi1))
    c1_rear = (x1 - offset1 * math.cos(phi1), y1 - offset1 * math.sin(phi1))

    # 车辆 2 的两个圆心
    c2_front = (x2 + offset2 * math.cos(phi2), y2 + offset2 * math.sin(phi2))
    c2_rear = (x2 - offset2 * math.cos(phi2), y2 - offset2 * math.sin(phi2))

    # 计算 4 个圆对的最小距离
    circles1 = [c1_front, c1_rear]
    circles2 = [c2_front, c2_rear]

    min_dist = float('inf')
    for c1 in circles1:
        for c2 in circles2:
            center_dist = math.sqrt((c2[0] - c1[0]) ** 2 + (c2[1] - c1[1]) ** 2)
            surface_dist = center_dist - r1 - r2
            min_dist = min(min_dist, surface_dist)

    return min_dist



