# coding=utf-8

import sys
import os

# 确保traffic_model能被找到
script_dir = os.path.dirname(os.path.abspath(__file__))
if script_dir not in sys.path:
    sys.path.insert(0, script_dir)

'''
2024.4.26：修改了ccbf_conctroler的加速度和方向盘转角逻辑，换道且不碰撞则给加速度；增加了车辆碰撞检测函数，计算未来1.5s后碰撞情况；修改csf选择障碍物逻辑，之前为选择
        三车道前车和目标车道后车，现在改为最近的四辆车。
2024.5.20:修改ccbf参数；修改eval_function，将碰撞检测的safe_dis反映到当前车道的eval_value，当safe_dis<1时，
        eval_value减少20%到50%；ccbf控制器输出的控制量加规则约束，分两大状态，换道和跟驰状态，采用前车距离，当前速度，碰撞时间，碰撞距离等进行约束；
        判断前车后车用自车坐标系下，车头x来判断，
2024.5.31 check_id_safe函数修改，避免来回换道,csf加速度约束

'''

import pickle
import grpc,copy,random,math,time,os,csv
import numpy as np
import pandas as pd
from traffic_model.podar import PODAR

from typing import Dict, Tuple, Callable, Optional

from traffic_model.utils.ccbf import ccbf_controller_v4 as controller_v4
# from traffic_model.utils.ccbf import eclbf_controller_v2 as controller_v4
# from traffic_model.utils.ccbf import ecbf_controller_v4 as controller_v4
from traffic_model.utils.ccbf.obstacle import Obstacle
# 注释掉 gRPC 相关导入（如果需要请安装 openapi 包）
# from risenlighten.lasvsim.process_task.api.cosim.v2 import simulation_pb2
# from risenlighten.lasvsim.process_task.api.cosim.v2 import simulation_pb2_grpc
# from risenlighten.lasvsim.process_task.api.cosim.v2 import scenario_pb2
# from risenlighten.lasvsim.process_task.api.cosim.v2 import scenario_pb2_grpc
from shapely.geometry import box,Polygon

from dataclasses import dataclass
from traffic_model.global_values import global_value
from traffic_model.utils.other_controler import track_pid_1 as PID
from scipy.interpolate import interp1d
import statistics
# from scipy.stats import beta

# credentials = grpc.ssl_channel_credentials(
#     root_certificates=open('qianxing-grpc.risenlighten.com_public.crt', 'rb').read()
# )

model_params= dict(
    bias_lat_miu=0,        #纵向位置偏差均值
    bias_lat_var=0.2,      #纵向位置偏差方差
    bias_v_miu=14,        #纵向速度偏差均值
    bias_v_var=2.5,      #纵向速度偏差方差
    driver_nou_miu=0.5,    #random.randint(1,10)*0.1,          #驾驶员激进系数（增大），期望速度（变大），期望间距（变小），转向期望间距（变小）
    driver_nou_var=0.2
)               #6个参数,激进系数分布，设置均值和方差，控制器参数一起标定

controller_params=dict(
    P2=1.5,#y,2.8，0.5,1.5
    P3=1.5,#phi ,2.8,2.0,1.5
    P4=0.02#vx,0.02,0.05
    #(0.5,1.5,0.02)
    #(0.5,2.0,0.05)
    #(1.5,1.5,0.02)
)

abnormal_behv_str={1:'加塞',2:'向右超车',3:'连续换道',4:'压线行驶',5:'骑线行驶',
                   6:'变速行驶',7:'慢车道高速行驶',8:'快车道慢速行驶',9:'快车道停车',10:'急刹车',
                   11:'车道内倒车',12:'蛇形驾驶',13:'龟速驾驶',14:"不按导向行驶"}
                    #1,6,7,9,10
# driver_delay=min(1/model_params['driver_nou'],3),  #驾驶员反应时间
test_dict=dict(bias=0,nou=0,v_target=0)

keyword_d={
    1:'OOR',
    2:'SUB',
    3:'DOL',
    4: 'OORH',
    5: 'SUBH',
    6: 'DOLH',
}


class Point:
    def __init__(self, x, y):
        self.x = x
        self.y = y

    def __repr__(self):
        return f"Point({self.x}, {self.y})"

#控制车辆类
class Surr(object):
    def __init__(self,id,vehicle,test_dict={},neighbor=None):
        self.test=False
        self.neighbor=neighbor
        self.mobil_enabled=test_dict['mobil_enabled'] if 'mobil_enabled' in test_dict else False #使用mobil模型
        self.abnormal_on = test_dict['abnormal_on'] if "abnormal_on" in test_dict else True
        self.mobil_lc=False
        self.veh_nav_list=[]
        self.junction_vehs,self.risk_vehIds=[],[]
        self.lc_tag=False
        self.id=id
        self.d=3.2
        self.thita=0.0 #veh_phi-self.phi表示前车和自车航向角差
        self.lane_num = 0
        self.safe_time = 0
        self.short_path_idx=0
        self.dis_to_next_junction=0.0
        self.abnormal_status= {}  #{'i_beha':2,'status':0},status:0，表示符合触发条件，1，分步行为第一步完成，2，表示异常行为完成
        self.lane_change_time,self.lane_change_times,self.LC_desir_time,self.v_A,self.J_max_id,self.step_tag,self.abnormal_run_time,self.i_beha,self.y_bias,self.v_slow=0,0,0,0.,0,0,0,0,0.,0.
        self.LC_motiva_times,self.LC_deltaV,self.LC_lastV,self.LC_lastTime,self.LC_time=0,0,0,0,0
        self.center_line_y=0.
        self.Length,self.Width,self.Weight=vehicle['Length'],vehicle['Width'],vehicle['Weight']     #传vehicle信息，改车的长宽质量
        self.max_dec,self.max_acc,self.x,self.y,self.phi,self.u,self.v,self.acc_lon,self.lane_rad,self.dis_to_link_end,self.selected_path_id=-7.0,2.0,0.,0.,0.,0.,0.,0.,0.,0.,0.
        self.phi_last,self.vcl_real_dis,self.vcl_u,self.TTC,self.THW=0.,0.,0.,0.,0.
        self.ref_x,self.ref_y,self.ref_phi,self.ref_u,self.new_phi=0.,0.,0.,0.,0.
        self._integral, self._pre_error,self.random_value,self.curve_degree = 0, 0,  0, 0.
        self.link_lane_num,self.nearest_vehs = [],[]
        self.acc_eque=[]#加速度序列
        self.dis_to_cul_link_end,self.pre_dis_to_link = 0.,0.
        self.position_type=''   #multilane:多车道,junction:交叉路口,roundabout:环岛
        self.junction_id=''
        self.path_type =''
        self.risk_veh_id=''
        self.map_style=0
        self.lane_idx=0
        self.vcl_lat_dis=0.
        self.csf_time=0
        self.c_time=0
        self.pre_acc=0.
        self.pre_steer=0.
        self.is_danger=False
        self.lane_dict={}
        self.ego_lane_dict={}
        self.val_safe_d={}
        self.val_traffic_d={}
        self.safe_dis_nb={}
        self.J_value_junc={}
        self.safe_dis,self.accel_raw,self.steer_raw=0.,0.,0.
        self.static_path,self.all_veh_info,self.beha_list,self.links_length=[],[],[],[]
        self.nearest_vehs=[]
        self.matched_static_path,self.matched_static_path_array,self.matched_static_path_veh,self.xy_lane,self.ego,self.i_beha_condition_info = {},{},{},{},{},{}
        self.lane_id,self.link_id,self.segment_id,self.old_lane_id,self.ego_info= '','','','',''
        self.bias_lat = random.gauss(model_params['bias_lat_miu'], model_params['bias_lat_var']) if not self.mobil_enabled else test_dict['latBias'] # 驾驶道路中心线横向偏差
        # self.bias_lat=0.
        # self.bias_v = random.gauss(model_params['bias_v_miu'], model_params['bias_v_var'])  # 驾驶道路速度偏差
        self.target_v = random.gauss(model_params['bias_v_miu'], model_params['bias_v_var']) if not self.mobil_enabled else test_dict['v']  # 驾驶道路速度偏差
        # if self.id in ['ego']:self.target_v=random.uniform(6,8)
        # self.target_v=random.uniform(12,14)
        # self.target_v = 15 if self.id=='ego' else 10

        self.driver_nou = random.gauss(model_params['driver_nou_miu'], model_params['driver_nou_var']) if 'nou' not in test_dict else test_dict['nou']
        self.driver_nou=np.clip(self.driver_nou,0,1)
        # self.driver_nou=beta(1.5,1.5).rvs()
        self.beha_done,self.beha_stop=False,False
        self.cof=1.0
        self.test_veh_id=''
        self.beha_num=0
        self.use_api='v1'

        #==============================new controler=================================================

        self.DT = 0.02  # todo 调试控制代码   0.05
        controller_type='PID'
        self.global_value = global_value()
        ccbf_controller_ = self.global_value.get_ccbf_controller_value()
        self.ccbf_controller_=controller_v4
        if controller_type=='PID':
            self.controller=PID.PIDPathFollower(dt=0.1)
        if controller_type=='CSF':

            if ccbf_controller_:
                self.controller=ccbf_controller_
            else:
                self.controller = self.ccbf_controller_.CCBF_Controller(dt=self.DT, b_lp_filter=False)
                self.controller.BuildCCBF(controller_params['P2'],controller_params['P3'],controller_params['P4'])  # initialization
                # self.controller = self.ccbf_controller_.CCBF_Controller()
                self.global_value.set_ccbf_controller_value(self.controller)


    def update(self, all_peds_info:list, veh_info:tuple, nearest_veh_pos:list,all,light_status,dis_to_next_junction, static_paths,nav_info, cof=[1,1,1,1],i_beha=0,
               case_info=None,AV_TEST=False,ego_veh=None):
        '''

        :return:
        '''
        if case_info is None:
            case_info = dict(test_veh_id='ego')
            self.test_veh_id = 'ego'

        else:
            self.test_veh_id=case_info['test_veh_id']
        self.all_veh_info = nearest_veh_pos
        self.all_peds_info=all_peds_info
        self.lane_change_time+=1
        vehicle=veh_info[0]
        move_info=veh_info[1]
        self.x=vehicle.point.x
        self.y=vehicle.point.y
        self.phi=vehicle.phi
        self.phi=self.phi-2*math.pi if self.phi>5 else self.phi
        self.u=move_info.u
        self.v=move_info.v
        self.dis_to_next_junction=dis_to_next_junction
        self.acc_lon=move_info.u_acc
        self.acc_w = move_info.w_acc
        self.lane_id=vehicle.lane_id
        self.map_style=self.get_map_str() #0表示sg1-lk1-la1风格，1表示were-were-were-ewer风格
        self.link_id=vehicle.link_id
        self.segment_id=vehicle.segment_id
        self.junction_id=vehicle.junction_id
        if self.junction_id:print("路口id：",self.junction_id)
        junc_ids=[k for k,item in all[3].items() if item.lane_id=='' and abs(item.point.x-self.x)<30 and abs(item.point.y-self.y)<30]
        self.junction_vehs=[{id:(all[3][id],all[4][id],all[2][id])} for id in junc_ids if id!=self.test_veh_id]
        for veh in self.junction_vehs:
            for key,value in veh.items():
                print(f"最近的路口车辆：{key},{value[0]}")
            if veh not in self.all_veh_info:
                self.all_veh_info.append(veh)
        if self.id!=self.test_veh_id:
            self.ego_lane_dict=ego_veh.lane_dict

        # self.links_length=links_length
        # self.link_lane_num=link_lane_num
        self.dis_to_cul_link_end=vehicle.dis_to_lane_end
        self.dis_to_link_end=vehicle.dis_to_lane_end
        # if self.pre_dis_to_link==0:self.pre_dis_to_link = self.dis_to_link_end
        # elif abs(self.dis_to_link_end - self.pre_dis_to_link) < 4:
        #     self.pre_dis_to_link = self.dis_to_link_end
        # else:self.dis_to_link_end = self.pre_dis_to_link
        print(f'x:{self.x:.2f},y:{self.y:.2f},u:{self.u:.2f},phi:{self.phi:.4f},cl_time:{self.lane_change_time},'
              f'lane_id:{self.lane_id},link_id:{self.link_id},junction_id:{self.junction_id},dis_to_end:{self.dis_to_link_end:.2f},dis_to_junction:{self.dis_to_next_junction:.2f},期望速度：{self.target_v},激进系数:{self.driver_nou}')
        self.static_path = static_paths
        if len(self.static_path.reference_lines)!=self.lane_num:
            self.lane_num = len(self.static_path.reference_lines)
        self.path_type = self.static_path.reference_lines[0].lane_types[0]
        self.position_type=self.get_position_type()
        self.veh_nav_list=nav_info[0]
        print("车辆处在：",self.position_type)
        if self.position_type !='junction':
            print('路径条数：',len(self.static_path.reference_lines))
            # self.nav_list=self.static_path.reference_lines[self.lane_idx-1].lane_ids
            nav_idxs=self.get_nav_idx(nav_info)
            self.short_path_idx=0
        print('静态路径点数量:',len(self.static_path.reference_lines[0].points))
        self.static_path_match_new()

        # if AV_TEST:return None #如果不控制AV，则在此处返回

        self.lane_rad=self.cul_lane_rad()  #todo 用道路中心线计算
        if self.id!=case_info['test_veh_id']:
            # self.ego_info = list(filter(lambda d: d.id[:3] == 'ego', self.all_veh_info))[0]
            self.ego_info=self.get_veh_info_from_traffic_new(case_info['test_veh_id'])


        if self.position_type in ['lane','roundabout'] and self.lane_id !='':
            if self.position_type=="lane":
                pass
            else:
                nearest_veh_pos=self.get_roundabout_vehs(nearest_veh_pos)
            vehs_relation=self.find_vehs(nearest_veh_pos)

            c_time_begin = time.time()
            self.safe_dis, points, self.safe_dis_nb = self.check_collide()
            c_time_end = time.time()
            print(f'c_time:{c_time_end - c_time_begin:.6f}')

        else:
            # vehs_relation=dict(v1l=[],v2l=[],v3l=[],v1f=[],v2f=[],v3f=[])
            vehs_relation = self.initialize_veh_dict()
            self.safe_dis=1.0
            vehs_junc = self.find_vehs_junc(nearest_veh_pos)

        eval_value = {'J_value': {1: 0, 2: 0, 3: 0}, 'val_safe': {1: 0, 2: 0, 3: 0}, 'val_traffic': {1: 0, 2: 0, 3: 0},
                      'lane_change_times': self.lane_change_times}
        self.i_beha=i_beha
        strategy_dis=65
        if i_beha==0 :
            if 'i_beha' in case_info:
                if 0 not in case_info['i_beha']:
                    if self.id == case_info['test_veh_id']:
                        if self.position_type in ['lane', 'roundabout'] and self.lane_id != '':
                            J_value, val_safe_d, val_traffic_d = self.eval_path(cof)
                            eval_value = {'J_value': J_value, 'val_safe': val_safe_d, 'val_traffic': val_traffic_d,
                                          'lane_change_times': self.lane_change_times}
                            self.selected_path_id=self.lane_idx if not case_info['lane_i_ego'] else case_info['lane_i_ego']
                            # 战略换道
                            if self.dis_to_next_junction<strategy_dis and nav_idxs:
                                print("战略换道3", nav_idxs)
                                self.strategy_LC(nav_idxs)
                        else:
                            eval_value = self.eval_function_junc()

                    elif case_info['is_ego_leader']:
                        self.selected_path_id=self.lane_idx
                    else:
                        if self.position_type in ['lane', 'roundabout']:
                            if self.mobil_enabled:
                                self.get_mobil_decision()
                            else:
                                eval_value = self.eval_function(cof)
                            # 战略换道
                            if self.dis_to_next_junction < strategy_dis and nav_idxs:
                                print("战略换道4", nav_idxs)
                                self.strategy_LC(nav_idxs)
                        else:
                            eval_value = self.eval_function_junc()

                else:
                    if self.position_type == 'lane':
                        if self.mobil_enabled:
                            self.get_mobil_decision()
                        else:
                            eval_value = self.eval_function(cof)
                        # 战略换道
                        if self.dis_to_next_junction<strategy_dis and nav_idxs:
                            print("战略换道1",nav_idxs)
                            self.strategy_LC(nav_idxs)
                            print("选择的战略换道路径：",self.selected_path_id)
                    elif self.position_type == 'junction':
                        eval_value = self.eval_function_junc()
                    else:
                        if self.mobil_enabled:
                            self.get_mobil_decision()
                        else:
                            eval_value=self.eval_function(cof)

            else:
                if len(self.beha_list) != 0:  # todo test
                    print(f'发生过的异常行为类型列表,beha_list:{self.beha_list}')
                    # self.selected_path_id = self.lane_idx  # 执行完异常行为后继续

                if self.position_type in ['lane','roundabout'] and self.lane_id !='' :
                    if self.mobil_enabled:
                        self.get_mobil_decision()
                    else:
                        eval_value = self.eval_function(cof)
                    # 战略换道
                    if self.dis_to_next_junction<80 and nav_idxs:
                        print("战略换道2",nav_idxs)
                        self.strategy_LC(nav_idxs)

                else:
                    eval_value = self.eval_function_junc()
            print(f"离交叉口距离：{self.dis_to_next_junction}")


        else:

            if self.position_type in ['lane', 'roundabout'] and self.lane_id != '':
                J_value,val_safe_d,val_traffic_d=self.eval_path(cof)
                eval_value = {'J_value': J_value, 'val_safe': val_safe_d, 'val_traffic': val_traffic_d,
                              'lane_change_times': self.lane_change_times}
                if self.mobil_enabled:
                    self.get_mobil_decision()
                else:
                    self.get_path_id(i_beha,nav_idxs)


                #todo test

                # if val_safe_d[self.selected_path_id] < 0.7 and self.lane_idx!=self.selected_path_id:
                #     # if val_safe_d[self.old_lane_id]>val_safe_d[self.selected_path_id]:
                #     if self.i_beha==0:
                #         self.selected_path_id = self.lane_idx
                #     else:
                #         if val_safe_d[self.selected_path_id] < 0.3:
                #             self.selected_path_id = self.lane_idx
                #         else:...


            else:
                eval_value = self.eval_function_junc()

                # self.get_path_id(i_beha)

            self.is_LC_complete_ex()
            # self.abnormal_status=dict(i_beha=i_beha,status=self.step_tag,beha_done=self.beha_done,beha_stop=self.beha_stop)
            print(f"行为执行时间：{self.abnormal_run_time},异常行为：{abnormal_behv_str[i_beha]},选择路径：{self.selected_path_id}")
        if self.selected_path_id not in list(self.matched_static_path_array.keys()):
            self.selected_path_id = list(self.matched_static_path_array.keys())[0]


        # self.selected_path_id=self.lane_idx #todo 保持当前车道 for test
        ref_path=self.matched_static_path_array[self.selected_path_id]
        self.get_track_info(i_beha,case_info,light_status)
        # new_ref_path = self.gen_new_static_path(ref_path, target_v=self.v_A,target_phi=self.lane_rad,y_bias=self.y_bias)
        # print(f"new_ref_path_x:{new_ref_path[0][0]},new_ref_path_y:{new_ref_path[1][0]},静态路径数量：{len(self.static_path.data)}")

        new_ref_path = self.add_phi_to_path(ref_path)
        csf_begin_time = time.time()
        # control_value=self.ccbf_controler(new_ref_path) if len(new_ref_path[0])>10 else [0.,0.]
        control_value=self.pid_controler(new_ref_path) if len(new_ref_path[0])>10 else [0.,0.]

        csf_end_time = time.time()
        self.csf_time=csf_time=csf_end_time-csf_begin_time
        print('csf时间：{:.5f}'.format(csf_time))
        self.reset(i_beha)
        return {'control_value':control_value,'sel_idx':self.selected_path_id,'eval_value':eval_value,'vehs_relation':vehs_relation,'abnormal_status':self.abnormal_status}
    def strategy_LC(self,nav_idxs):
        if self.position_type in ['lane','roundabout']:
            curr_idx=self.lane_idx

            if self.dis_to_next_junction<80:
                sign = np.sign(nav_idxs[0] - curr_idx)
                if self.lane_idx not in nav_idxs:
                    print('不在导航路径，战略换道')
                    for i in nav_idxs:
                        if abs(i-curr_idx)>1:
                            self.selected_path_id=curr_idx+sign*1
                        elif abs(i-curr_idx)==1 and self.dis_to_next_junction<60 and self.val_safe_d[i]>0.7:
                            self.selected_path_id=i
                        else:continue
                else:self.selected_path_id=self.lane_idx

    def link(self,other):
        self.neighbor=other

    def get_key_by_value(self,value):
        res=[k for k, v in self.lane_dict.items() if v == value]
        if len(res)==0:
            res=[k for k, v in self.ego_lane_dict.items() if v == value]
        return res[0]

    def reset(self,i_beha):
        self.matched_static_path.clear()
        self.matched_static_path_array.clear()
        self.matched_static_path_veh.clear()
        if self.beha_done or self.beha_stop:
            if self.beha_done:
                self.beha_list.append(i_beha)
                # self.beha_num+=1
            self.step_tag = 0
            self.i_beha = 0
            self.J_max_id = self.lane_idx
            self.c_time += 1
            if self.beha_stop:self.y_bias=0
            self.abnormal_run_time =0

        self.abnormal_status = dict(i_beha=i_beha, status=self.step_tag, beha_done=self.beha_done,
                                    beha_stop=self.beha_stop)
    def get_roundabout_vehs(self,nearest_veh_pos):
        print(len(nearest_veh_pos))
        roundabout_vehs=[item for item in nearest_veh_pos if list(item.values())[0][0].link_id==self.link_id]
        return roundabout_vehs


    def get_map_str(self):
        if self.lane_id.split('_')[0][:2]=="sg":
            return 0
        else:return 1
    def get_nav_idx(self,nav_info):
        #veh_nav_list:导航信息，link顺序表
        idxs=[] #todo
        # curr_lk_idx=veh_nav_list.index(self.link_id)

        for i,item in enumerate(self.static_path.reference_lines):
            if self.map_style == 0:
                if len(nav_info[0])>1 and item.lane_ids[-1].split('_')[:2]==nav_info[0][1].split('_'):
                    idxs.append(i+1)
            else:
                if self.link_id in nav_info[0]:
                    ii = i + 1
                    if nav_info[1]=='straight':
                        if ii in [1,self.lane_num]:continue
                        idxs.append(ii)
                    elif nav_info[1]=='left':
                        if ii!=1:continue
                        idxs.append(ii)
                    elif nav_info[1] == 'right':
                        if ii != self.lane_num: continue
                        idxs.append(ii)
                    else:
                        if ii not in [1,self.lane_num]:continue
                        idxs.append(ii)
        return idxs

    def get_veh_info_from_traffic_new(self,veh_id):
        res=None
        for item in self.all_veh_info:
            if list(item.keys())[0] == veh_id:
                res = item
                break
            else:continue
        return res

    def cul_IDM_ctrl(self, leader,  s0=2.0, T=1.5, a_max=1.0, b=1.5, delta=4):
        """
            计算基于 IDM（Intelligent Driver Model）的加速度。

            :param v: 当前车辆速度（m/s）
            :param leader: 前车信息
            :param s0: 最小间距（m），默认值为2.0
            :param T: 安全时间头距（s），默认值为1.5
            :param a_max: 最大加速度（m/s²），默认值为1.0
            :param b: 舒适减速度（m/s²），默认值为1.5
            :param delta: 加速度指数，默认值为4
            :return: 当前车辆的加速度（m/s²）
            """
        #计算前车距离
        # real_dis, v_l = self.get_block_info(v_lead)
        if self.abnormal_on:
            [s0,T,a_max,b]=[1.0,1.0,2.0,3.0]
        if leader:
            fpoint_ = world_to_self_car(leader['x'], leader['y'], self.x, self.y, self.phi)
            front_veh_real_x = max(fpoint_[0] - 0.5 * (self.Length + leader['Length']), 0.001)
            car_leader_u = leader['u']
        else:front_veh_real_x,car_leader_u=100,30
        # 计算相对速度（当前车速减去前车速度）
        delta_v = self.u - car_leader_u

        # 计算安全距离 s_star
        s_star = s0 + self.u * T + (self.u * delta_v) / (2 * np.sqrt(a_max * b))

        # 防止除以零或负的安全距离
        s_star = max(s0, s_star)

        # 计算加速度
        acceleration = a_max * (1 - (self.u / self.target_v) ** delta - (s_star / front_veh_real_x) ** 2)

        return acceleration

    def cul_IDM_ctrl_2vehs(self,vehA:dict,vehB:dict, s0=2.0, T=1.5, a_max=1.0, b=1.5, delta=4)->float:
        if self.abnormal_on:
            [s0,T,a_max,b]=[1.0,1.0,2.0,3.0]

        fpoint_ = world_to_self_car(vehB['x'], vehB['y'], vehA['x'], vehA['y'], vehA['phi'])
        front_veh_real_x = max(fpoint_[0] - 0.5 * (vehB['Length'] + vehA['Length']), 0.001)
        car_leader_u=vehB['u']

        delta_v = vehA['u'] - car_leader_u

        # 计算安全距离 s_star
        s_star = s0 + vehA['u'] * T + (vehA['u'] * delta_v) / (2 * np.sqrt(a_max * b))

        # 防止除以零或负的安全距离
        s_star = max(s0, s_star)

        # 计算加速度(vehA['target_v']用当前车期望速度代替，假设两者一致)
        acceleration = a_max * (1 - (vehA['u'] / self.target_v) ** delta - (s_star / front_veh_real_x) ** 2)

        return acceleration

    def mobil_decision(self, lead_vehicle, veh_follower, new_lead_vehicle, new_veh_follower, p=0.5,
                       a_th=0.2):
        """MOBIL换道决策函数"""
        if self.abnormal_on:
            [p,a_th]=[0.1,0.1]

        veh = {"u": self.u, "Length": self.Length, "Width": self.Width, "x": self.x, "y": self.y, "phi": self.phi, }

        # 计算当前车道的加速度变化
        a_current = self.cul_IDM_ctrl(lead_vehicle)
        a_new = self.cul_IDM_ctrl(new_lead_vehicle)
        delta_a_ego = a_new - a_current  # 自己的加速度变化

        # 计算后车的加速度变化
        if not veh_follower or not lead_vehicle:
            delta_a_old_follower = 0
        else:
            a_follower_old = self.cul_IDM_ctrl_2vehs(veh_follower, veh)
            a_follower_new = self.cul_IDM_ctrl_2vehs(veh_follower, lead_vehicle)
            delta_a_old_follower = a_follower_new - a_follower_old  # 当前车道后车的加速度变化

        # 计算目标车道后车的加速度变化
        if not new_veh_follower or not new_lead_vehicle:
            delta_a_new_follower = 0
        else:
            a_new_follower_old = self.cul_IDM_ctrl_2vehs(new_veh_follower, new_lead_vehicle)
            a_new_follower_new = self.cul_IDM_ctrl_2vehs(new_veh_follower, veh)
            delta_a_new_follower = a_new_follower_new - a_new_follower_old  # 目标车道后车的加速度变化

        # MOBIL 换道条件
        mobil_score = delta_a_ego + p * (delta_a_old_follower + delta_a_new_follower)

        print(f"delta_ego_a:{delta_a_ego},delta_follower_a:{delta_a_old_follower},"
              f"delta_new_follower_a:{delta_a_new_follower},mobil_score:{mobil_score}")

        return mobil_score > a_th

    def get_mobil_decision(self):
        lead_vehicle = self.matched_static_path_veh[self.lane_idx][0]
        veh_follower = self.matched_static_path_veh[self.lane_idx][1]
        for i,vehs in self.matched_static_path_veh.items():
            new_lead_vehicle=vehs[0]
            new_veh_follower=vehs[1]
            if self.mobil_decision(lead_vehicle,veh_follower,new_lead_vehicle,new_veh_follower):
                self.selected_path_id=i
                self.mobil_lc=True
            else:self.selected_path_id=self.lane_idx
        print('mobil选择的路径id:',self.selected_path_id)


    def construct_cpath(self):
        #当前所在车道号，静态路径对应车道号，补充当前车道号静态路径
        spath_idx=list(self.matched_static_path_array.keys())[0]
        if spath_idx>self.lane_idx:
            self.matched_static_path_array[self.lane_idx] = [np.array([p - 3.2 * math.sin(self.lane_rad) for p in item]) if key == 0 else np.array([p + 3.2 * math.cos(self.lane_rad) for p in item])
                                                            for key,item in enumerate(list(self.matched_static_path_array.values())[0])]
        elif spath_idx<self.lane_idx:
            self.matched_static_path_array[self.lane_idx] = [np.array([p + 3.2 * math.sin(self.lane_rad) for p in item]) if key == 0 else np.array([p - 3.2 * math.cos(self.lane_rad) for p in item])
                                                            for key, item in enumerate(list(self.matched_static_path_array.values())[0])]
        else:
            if spath_idx==3:self.matched_static_path_array[2] = [np.array([p - 3.2 * math.sin(self.lane_rad) for p in item]) if key == 0 else np.array([p + 3.2 * math.cos(self.lane_rad) for p in item])
                                                            for key,item in enumerate(list(self.matched_static_path_array.values())[0])]
            if spath_idx==1:self.matched_static_path_array[2] = [np.array([p + 3.2 * math.sin(self.lane_rad) for p in item]) if key == 0 else np.array([p - 3.2 * math.cos(self.lane_rad) for p in item])
                                                            for key, item in enumerate(list(self.matched_static_path_array.values())[0])]

    def get_position_type(self):
        if self.link_id == '':
            ego_path_type = 'junction'
        if self.junction_id == '':
            ego_path_type = 'lane'
        if self.link_id != '' and self.junction_id != '':
            if self.dis_to_link_end >0.0:
                ego_path_type = 'lane'
            else:
                ego_path_type = 'roundabout'
        if self.link_id == '' and self.junction_id == '':
            if self.path_type == 'connection':
                ego_path_type = 'junction'
            else:
                ego_path_type = 'lane'
        return ego_path_type


    def get_block_ped(self)->bool:
        veh_point=[self.x,self.y]
        peds = get_nearest_peds(veh_point,self.all_peds_info)
        min_dis_t=999
        min_dis_l=[]
        if peds:
            for ped in peds:
                if ped.moving_info.position.lane_id!=self.lane_id:continue
                if self.dis_to_link_end - ped.moving_info.position.dis_to_link_end<0:continue
                min_dis = math.sqrt((ped.moving_info.position.point.x - self.x) ** 2 +
                                        (ped.moving_info.position.point.y - self.y) ** 2)
                min_dis_l.append(min_dis)
                min_dis_t=min(min_dis_l)
            if min_dis_t < 10:
                return True
            else:
                return False
        else:return False

        # ped=list(filter(lambda d: d.id == veh_id, self.all_peds_info))[0]
        #1 找离自车前方最近的一个人


    def get_path_id(self,i_beha,nav_idxs=[]): #todo 代码优化
        self.abnormal_run_time+=1
        condition1,condition2=False,False
        ego_dis_to_link = self.ego_info[self.test_veh_id][0].dis_to_lane_end
        ego_lane_id = self.ego_info[self.test_veh_id][0].lane_id
        print("ego_lane_id", ego_lane_id)
        if self.map_style!=0:
            ego_lane_idx = self.get_key_by_value(ego_lane_id)
        else:ego_lane_idx = int(ego_lane_id[-1])
        ego_u = self.ego_info[self.test_veh_id][1].u
        t_define = 2 if ego_u>10 else 1

        leader_list = [veh for veh in self.all_veh_info if list(veh.values())[0][0].lane_id == ego_lane_id and 0>list(veh.values())[0][0].dis_to_lane_end - ego_dis_to_link > -30]
        if leader_list:
            leader = leader_list[max(range(len(leader_list)), key=lambda idx: list(leader_list[idx].values())[0][0].dis_to_lane_end)]
            leader_dis_to_link = list(leader.values())[0][0].dis_to_lane_end
            leader_Length=list(leader.values())[0][2].base_info.length
        else:leader_dis_to_link,leader_Length=ego_dis_to_link-100,5
        ego_Length=self.ego_info[self.test_veh_id][2].base_info.length
        self.i_beha_condition_info['real_ego_dis_head'] = real_ego_dis_head = ego_dis_to_link - self.dis_to_link_end - 0.5 * (ego_Length - self.Length)
        self.i_beha_condition_info['real_ego_leader_dis']=real_ego_leader_dis=ego_dis_to_link-leader_dis_to_link- 0.5 * (leader_Length + ego_Length)
        self.i_beha_condition_info['real_ego_dis']=real_ego_dis=ego_dis_to_link-self.dis_to_link_end-0.5*(ego_Length+self.Length)
        if i_beha==1:#加塞
            if self.step_tag==0 and 0<real_ego_dis_head< self.Length:
                self.selected_path_id=int(ego_lane_idx)
                self.step_tag = 1
            # if self.step_tag == 1:self.selected_path_id=int(ego_lane_idx)
            if self.lane_idx == int(ego_lane_idx) and self.step_tag==1:self.step_tag = 2
        if i_beha==2:#右侧超车:1.判断与前车距离在阈值范围内，前车速度低于0.5倍限速即40km/h 2.选择的路径为当前路径的右侧 3.换道到右侧后，加速，等换道到左侧的条件， 4.选择当前路径的左侧
            if self.step_tag==0:
                self.selected_path_id=np.clip(int(ego_lane_idx)+1,1,self.lane_num)
                if self.val_safe_d[self.selected_path_id]<0.7:
                    self.selected_path_id=self.lane_idx
            if self.lane_idx > int(ego_lane_idx):
                self.step_tag = 1
            if self.step_tag==1:
                l_base=(ego_u-self.u)*t_define if ego_u>self.u else 2
                if real_ego_leader_dis>15:condition1 = True
                if real_ego_dis>l_base:condition2=True
                if condition1 and condition2:
                    self.selected_path_id=int(ego_lane_idx)
                    self.step_tag = 1.5
            if self.lane_idx==int(ego_lane_idx) and self.step_tag==1.5:
                self.step_tag=2
        if i_beha == 3:#连续换道
            if self.step_tag ==0:
                if self.lane_idx != int(ego_lane_idx) :
                    if abs(self.lane_idx - int(ego_lane_idx))==1:
                        self.selected_path_id = int(ego_lane_idx)              #case1:第一步到ego所在车道
                        self.step_tag = 1.2
                    if abs(self.lane_idx - int(ego_lane_idx))==2:
                        if self.lane_idx==1:
                            self.selected_path_id = self.lane_idx + 1
                        if self.lane_idx==3:
                            self.selected_path_id = self.lane_idx - 1
                        self.step_tag = 1.25

                else:                                                       #case2:第一步到ego相邻车道
                    if int(ego_lane_idx) !=1:
                        self.selected_path_id = int(ego_lane_idx) - 1
                    elif int(ego_lane_idx) !=3:
                        self.selected_path_id = int(ego_lane_idx) + 1
                    else:
                        self.selected_path_id = int(ego_lane_idx) + random.choice([-1,1])
                    self.step_tag = 1.3

            if self.step_tag in [1.2] and self.lane_idx==int(ego_lane_idx):        #case1:第二步到ego相邻车道
                if int(ego_lane_idx) not in [1, 3]:
                    self.selected_path_id = int(ego_lane_idx) + random.choice([-1,1])
                if int(ego_lane_idx)==1:
                    self.selected_path_id=int(ego_lane_idx)+1
                if int(ego_lane_idx)==3:
                    self.selected_path_id = int(ego_lane_idx) - 1
                self.step_tag = 1.5
            if self.step_tag in [1.25] and abs(self.lane_idx-int(ego_lane_idx))==1:
                self.selected_path_id = int(ego_lane_idx)
                self.step_tag = 1.7

            if self.step_tag in [1.3] and self.lane_idx!=int(ego_lane_idx):        #case2:第二步回到ego所在车道
                self.selected_path_id = int(ego_lane_idx)
                self.step_tag = 1.6


            if self.step_tag==1.5 and self.lane_idx!=int(ego_lane_idx):
                self.step_tag = 2

            if self.step_tag in [1.6,1.7] and self.lane_idx==int(ego_lane_idx):
                self.step_tag = 2#

        if i_beha  in [4,5,6,7,8,9]:#4,压线行驶/5,骑线行驶/6,变速行驶/7,慢车道高速/8,快车道慢行/9,快车道停车
            if i_beha ==7:
                self.selected_path_id = int(ego_lane_idx)+1
            else :
                self.selected_path_id = int(ego_lane_idx)


            if self.step_tag ==0:
                # self.selected_path_id = self.lane_idx
                self.step_tag = 1
            if self.step_tag == 1 and self.abnormal_run_time == 100:

                self.step_tag = 2


        if i_beha==10:
            self.selected_path_id = int(ego_lane_idx)
            self.step_tag = 1
            if self.step_tag == 1 and self.abnormal_run_time == 100:

                self.step_tag = 2
        if i_beha==11:
            ...
        if i_beha==12:
            ...
        if i_beha==13:
            ...
        if i_beha==14: #不按导向行驶
            if self.lane_idx in nav_idxs:
                if self.lane_idx==1:
                    self.selected_path_id = self.lane_idx+1
                elif self.lane_idx==self.lane_num:
                    self.selected_path_id = self.lane_idx-1
                else:

                    self.selected_path_id = self.lane_idx+np.sign(self.bias_lat)
            self.step_tag = 1
            if self.step_tag == 1 and self.abnormal_run_time == 100:
                self.step_tag = 2


        if self.step_tag==2:
            # self.abnormal_run_time = 0
            self.beha_done=True
            #todo test
            self.beha_num+=1
            # self.selected_path_id = self.lane_idx

        if  (self.step_tag>=1 and self.abnormal_run_time>200) :
            self.beha_stop = True
            # self.abnormal_run_time = 0
        if  abs(self.selected_path_id-self.lane_idx)>1 or \
                self.selected_path_id not in list(self.matched_static_path.keys()):
            self.selected_path_id = self.lane_idx

    def get_track_info(self,i_beha:int,case_info:dict,light_status):#todo 留速度，加一个速度偏置
        v_A = v_limit= self.target_v
        w_road = 3.2
        print('道路弯曲指数：',self.curve_degree)
        if self.curve_degree>0.2:
            # v_A=min(v_A,8.3)
            v_A = v_A*(1-0.4*np.clip(self.curve_degree,0,0.5))

        # if self.dis_to_link_end<30: v_A = max(((self.dis_to_link_end-5)  / 30) * v_A,0)

        if self.i_beha!=0:
            if self.id != case_info['test_veh_id']:
                ego_lane_id = self.ego_info[self.test_veh_id][0].lane_id
                ego_lane_idx=self.get_key_by_value(ego_lane_id)
                ego_u = self.ego_info[self.test_veh_id][1].u
            if i_beha==1:       #控制待控车速度
                v_A = max(ego_u+1,3)
            if i_beha == 2:  # 控制待控车速度
                v_A = max(ego_u*2.,self.target_v)
            if i_beha==4:#压线行驶
                if self.y_bias==0:
                    self.y_bias=random.choices([-1,1])[0]*(0.5*w_road-0.5*self.Width+round(random.uniform(0,0.25),2))
                v_A = ego_u * 0.8
            if i_beha==5:#骑线行驶
                if self.y_bias == 0:


                    if int(ego_lane_idx)!=1:
                        self.y_bias = random.choice([-1, 1]) * (
                                    0.5 * w_road - 0.5 * self.Width + round(random.uniform(0.25, 0.5 * self.Width), 2))
                    else:
                        self.y_bias = -(
                                    0.5 * w_road - 0.5 * self.Width + round(random.uniform(0.25, 0.5 * self.Width), 2))
                    v_A = ego_u * 0.8
            if i_beha==6:#变速行驶
                if self.v_slow==0:
                    self.v_slow = 0.5 * self.u
                v_high = 22
                values = [self.v_slow,v_high]
                index=int(self.abnormal_run_time/20) % len(values)
                v_A = values[index]     # 输出速度值
                print('执行低速：',self.v_slow,v_A) if index==0 else print('执行高速：',v_high,v_A)

            if i_beha==7:#慢车道高速行驶
                v_A=18
            if i_beha==8:#快速道慢行
                v_A=0.3*v_limit
            if i_beha==9:#快速道停车
                v_A=0
            if i_beha==10:#急刹车
                v_A=0
            if i_beha==14:#交叉口不按导向
                v_A=8.3

        else:
            if 'i_beha' in case_info:
                if case_info['is_ego_leader'] and case_info['v_leader']: v_A = case_info['v_leader']  # 控制前车速度
                # if self.id == case_info['test_veh_id'] and case_info['v_ego']: v_A = 8#case_info['v_ego']  # 控制ego车速度

        if self.position_type == 'junction' or self.dis_to_next_junction<50:
            v_A=np.clip(v_A,0.0,8.3)*0.8
            if self.curve_degree>1.5:v_A=0.6*v_A
        if light_status!=[]:
            print('信号灯状态：', ['无信号灯','红灯', '绿灯', '黄灯', ][light_status.current_signal])
            if light_status.current_signal in [1,3] and 0.0<self.dis_to_next_junction<10.0 and self.position_type != 'junction':
                v_A=0.0#1红灯，3为黄灯，车辆停车

        print('v_static_path={:<2.2f} y_bias={:<2.2f}  v_A={:<2.2f} 选择的车道:{}，step_tag:{},i_beha:{},done:{},stop:{}'.format(self.target_v,self.y_bias, v_A,self.selected_path_id,self.step_tag,self.i_beha,self.beha_done,self.beha_stop))
        self.v_A=v_A

    def cul_curve(self,a=0,b=80,path=None):
        path=[Point(item[0],item[1]) for item in path]
        P1=path[a]
        P2=path[b]
        if b<6:path_=self.interpolate_points(P1,P2)
        else:path_=path
        P2=path_[b]

        P3=path_[int((a+b)/2)]
        x=(P1.x+P2.x)/2
        y=(P1.y+P2.y)/2
        return abs(x-P3.x)+abs(y-P3.y)
    def cul_lane_rad(self):
        # waypoints = list(self.matched_static_path.values())[0]
        waypoints = list(self.static_path.reference_lines[0].points)
        if len(waypoints)<6:
            waypoints=self.interpolate_points(waypoints[0],waypoints[-1])
        print(f'waypoins长度：{len(waypoints)}，静态路径集：{list(self.matched_static_path_array.keys())}')
        # waypoints_t = np.array([[item.x,item.y] for item in waypoints])
        waypoints_=self.interpolate_reference_path(waypoints)
        closest_idx=0    #静态路径接口给了自车前方的所有道路中心线点，所以closest_idx=0
        waypoints_c = waypoints_[closest_idx:closest_idx + 41]
        try:
            def angle_with_horizontal_axis(x1, y1, x2, y2):
                # 计算向量的 x 和 y 分量
                dx = x2 - x1
                dy = y2 - y1

                # 计算向量与水平轴的夹角（弧度）
                angle_radians = math.atan2(dy, dx)

                # 将弧度转换为角度
                angle_degrees = math.degrees(angle_radians)

                # 确保角度在 0 到 360 度之间
                angle_degrees = angle_degrees % 360

                return angle_radians,angle_degrees

            lane_rad,lane_angle=angle_with_horizontal_axis(waypoints_c[0][0],waypoints_c[0][1],waypoints_c[2][0],waypoints_c[2][1])
            print(f'计算得到的lane_rad:{lane_rad},新函数计算度数：{lane_angle}')

            return lane_rad # unit is rad
        except:return self.lane_rad # unit is rad

    def get_veh_around(self,all_vehs_pos:list)->tuple:
        """
        1.整个地图的车辆
        2.根据距离筛选出最近的10辆
        """
        ego_point=[self.x,self.y]
        # all_vehs_pos只有和自车同路段的车辆，所以要添加junction的最近的车辆

        # all_vehs_pos_j=all_vehs_pos.append(junc_vehs)
        # for veh in self.junction_vehs:
        #     all_vehs_pos.append(veh)

        veh_around=[{'id':list(item.keys())[0], 'x':list(item.values())[0][0].point.x, 'y':list(item.values())[0][0].point.y, 'lane_id':list(item.values())[0][0].lane_id,
                     'segment_id':list(item.values())[0][0].segment_id,'link_id':list(item.values())[0][0].link_id} for item
                              in all_vehs_pos if list(item.keys())[0] != self.id]
        nearest_veh_id_around = []
        if veh_around:
            # 得到指定范围内周车

            nearest_vehs =self.nearest_vehs= get_nearest_vehs(ego_point, veh_around, 100, 10)
            # print("原始最近的车辆：",nearest_vehs)
            # if self.map_style!=1:
            #     nearest_veh_id_around = list(map(lambda x: x['id'] if x['lane_id'].split('_')[0]==self.segment_id else '', nearest_vehs))
            # else:
            #     nearest_veh_id_around =list(map(lambda x: x['id'] if x['segment_id']==self.segment_id else '', nearest_vehs))
            nearest_veh_id_around = list(map(lambda x: x['id'] , nearest_vehs))
            # nearest_veh_id_around=[id for id in nearest_veh_id_around if id]
            print("nearest_veh_id_around:",nearest_veh_id_around)

        return nearest_veh_id_around

    def initialize_veh_dict(self):
        # 初始化字典，键名根据 num 控制
        vehs_d = {}
        if self.lane_num>1:
            for i in range(1, self.lane_num + 1):
                # 动态生成键名
                vehs_d[f'v{i}l'] = []
                vehs_d[f'v{i}f'] = []
        else:
            idx = max(1, self.lane_idx) if self.lane_idx > 0 else 1
            vehs_d[f'v{idx}l'] = []
            vehs_d[f'v{idx}f'] = []

        return vehs_d
    def find_vehs(self,vehs_pos:list):
        #1.通过静态路径中（x,y）和车辆（x,y）距离最小判断车辆属于哪条静态路径

        vehs_list=self.get_veh_around(vehs_pos)
        print("vehs_list:",vehs_list)
        def get_link_id(value):
            for i in range(len(self.veh_nav_list)):
                if self.veh_nav_list[i]==value:
                    return i+1
            return 0


        # def judge_fOrl(veh:dict):
        #     new_x, new_y = world_to_self_car(veh['x']+veh['Length']/2-self.Length/2, veh['y'], self.x, self.y, self.phi)[:2]
        #     if veh['link_id']==self.link_id:
        #         if ((veh['dis_to_link']>self.dis_to_link_end and abs(veh['dis_to_link']-self.dis_to_link_end)<100)
        #                 or new_x<0):
        #             return False #False：表示后车，True表示前车
        #         else:return True
        #     elif not self.map_style and int(veh['link_id'][-1])>int(self.link_id[-1]):
        #         return True
        #     elif self.map_style and get_link_id(veh['link_id'])>get_link_id(self.link_id):
        #         return True
        #     else:return False

        def judge_fOrl( veh:dict):
            new_x, new_y = world_to_self_car(veh['x'] + veh['Length'] / 2 - self.Length / 2, veh['y'], self.x, self.y,
                                             self.phi)[:2]
            thita = veh['phi'] - self.phi
            y_dis = abs(new_y) - 0.5 * (
                    self.Width + veh['Width'] * math.cos(thita) + veh['Length'] * math.sin(thita))
            new_y_condition = y_dis > 0.5
            if veh['lane_id'] != self.lane_id: new_y_condition = False
            if veh['link_id'] == self.link_id:
                # 同一路段：优先使用 dis_to_link（道路里程）
                if ((veh['dis_to_link'] > self.dis_to_link_end and abs(veh['dis_to_link'] - self.dis_to_link_end) < 100)
                        or new_x < 0 or new_y_condition):
                    f_bool = False
                    # return False  # 后车
                else:
                    # return True  # 前车
                    f_bool = True
            else:
                # 不同路段：完全依赖几何投影（或接入地图拓扑）
                # 注意：由于不同路段，dis_to_link 不可比，故只用 new_x
                f_bool = new_x >= 0 and not new_y_condition  # 前车 if 纵向投影为正
            return (f_bool, new_y, new_y_condition)

        nearest_vehs = self.nearest_vehs=[self.get_veh_info_from_traffic(veh_id) for veh_id in vehs_list]
        # print("最近的车辆：",self.nearest_vehs)


        # 示例：初始化一个包含3对键的字典

        vehs_d = self.initialize_veh_dict()
        if self.position_type in ['lane','roundabout'] and self.lane_id!='':
            self.get_xy_translane()
        def get_d(idx):
            x0=self.xy_lane[idx]['x']
            y0=self.xy_lane[idx]['y']
            b=y0-np.tan(self.lane_rad)*x0
            return abs(-np.tan(self.lane_rad)*veh['x']+veh['y']-b)/np.sqrt(np.tan(self.lane_rad)**2+1)  #点到直线距离
        for veh in nearest_vehs:
            #todo 不能使用自车的静态路径keys
            if self.map_style==0:
                if veh['lane_id']=='':continue
                # print("DEBUG:967")
                idx_=int(veh['lane_id'][-1])
                if idx_ not in list(self.matched_static_path_array.keys()):continue
                idx=idx_
            else:
                idx={v: k for k, v in self.lane_dict.items()}.get(veh['lane_id'])
                if idx == None:
                    y_condition = judge_fOrl(veh)[2]
                    new_y = judge_fOrl(veh)[1]
                    if y_condition:
                        idx = self.lane_idx
                    elif new_y > 0:
                        idx = np.clip(self.lane_idx - 1, 1, self.lane_num - 1)
                    else:
                        idx = np.clip(self.lane_idx + 1, 1, self.lane_num)

            if idx>3 or idx<1:continue
            vehs_l,vehs_f=vehs_d[f'v{idx}l'],vehs_d[f'v{idx}f']

            if not judge_fOrl(veh)[0]:exec('vehs.append(value)',{'vehs':vehs_f,'value':veh})
            else:exec('vehs.append(value)',{'vehs':vehs_l,'value':veh})

        for key,vehs in vehs_d.items():
            vehs_d[key]=order_vehicles(self,vehs) if vehs else []
        print(f"DEBUG: lane_num = {self.lane_num}")
        if self.lane_num>1:
            for i in range(1, self.lane_num+1):
                # 动态赋值
                if i>self.lane_num:continue
                self.matched_static_path_veh[i]=[vehs_d[f'v{i}l'],vehs_d[f'v{i}f']]
                print(f'车道{i}:{self.matched_static_path_veh[i]}')
        else:
            idx = max(1, self.lane_idx) if self.lane_idx > 0 else 1
            self.matched_static_path_veh[idx]=[vehs_d[f'v{idx}l'],vehs_d[f'v{idx}f']]
            for key,value in self.matched_static_path_veh.items():
                print(f'车道{key}:{value}')
        return vehs_d

    def find_vehs_junc(self,vehs_pos:list):
        nearest_vehs=[]
        ego_point = [self.x, self.y]

        veh_around = [
            {'id': list(item.keys())[0], 'x': list(item.values())[0][0].point.x, 'y': list(item.values())[0][0].point.y,
             } for item in vehs_pos if list(item.keys())[0] != self.id and
                                       list(item.values())[0][0].junction_id==self.junction_id ]
        nearest_veh_id_around = []
        if veh_around:
            # 得到指定范围内周车

            nearest_vehs = get_nearest_vehs(ego_point, veh_around, 40, 5)
            nearest_veh_id_around = list(
                map(lambda x: x['id'] , nearest_vehs))
            nearest_veh_id_around = [id for id in nearest_veh_id_around if id]
            print('交叉口车辆：',nearest_veh_id_around)
            nearest_vehs = self.nearest_vehs = [self.get_veh_info_from_traffic(veh_id) for veh_id in nearest_veh_id_around]
        return nearest_vehs

    def point_rectangle(self,veh:dict)->tuple:
        x = veh['x']
        y = veh['y']
        L = veh['Length']
        W = veh['Width']
        phi=veh['phi']
        new_list=[]

        A = (x - L / 2 * np.cos(phi) - W / 2 * np.sin(phi), y + W / 2 * np.cos(phi) - L / 2 * np.sin(phi))
        B = (x - L / 2 * np.cos(phi) + W / 2 * np.sin(phi), y - W / 2 * np.cos(phi) - L / 2 * np.sin(phi))
        C = (x + L / 2 * np.cos(phi) + W / 2 * np.sin(phi), y - W / 2 * np.cos(phi) + L / 2 * np.sin(phi))
        D = (x + L / 2 * np.cos(phi) - W / 2 * np.sin(phi), y + W / 2 * np.cos(phi) + L / 2 * np.sin(phi))

        for item in [A, B, C, D]:
            new_x,new_y=world_to_self_car(item[0],item[1],self.x,self.y,self.phi)[:2]
            new_list.append((new_x,new_y))
        maxp = max(new_list, key=lambda x: x[1])
        maxpy=maxp[1]
        minp = min(new_list, key=lambda x: x[1])
        minpy=minp[1]

        print(maxp, minp)
        return maxpy, minpy


    def get_block_info(self, car_leader):
        # 1.当前车道和其他车道的前车进行距离比较，2.其他车道的前车如果abs(phi)>0.2，将该前车放到候选列表，3.将候选列表中的前车与当前车道前车比较，选择离自车最近的
        # global condition
        # if car_leader:
        # car_leader = self.matched_static_path_veh[self.lane_idx][0]

        if car_leader:
            fpoint = [car_leader['x'], car_leader['y'], car_leader['phi']]
            fpoint_ = world_to_self_car(fpoint[0], fpoint[1], self.x, self.y, self.phi)
            # print('前车old:', fpoint, '前车new:', fpoint_)
            # print('前车转换后坐标x:{:.2f},前车id:{}'.format(fpoint_[0], car_leader['id']))
            front_veh_real_x = max(fpoint_[0] - 0.5 * (car_leader['Length'] + self.Length), 0.001)
            car_leader_u = car_leader['u']

            # if fpoint_[1] > 2: front_veh_real_x += 100.#6.
            # if car_leader['lane_id'] == self.lane_id:

            thita=car_leader['phi']-self.phi
            self.vcl_lat_dis = abs(fpoint_[1]) - 0.5 * (self.Width + car_leader['Width']*math.cos(thita)+car_leader['Length']*math.sin(thita))
            if self.vcl_lat_dis>0.5:
                front_veh_real_x=100.0
                car_leader_u=30.0
            # self.vcl_real_dis, self.vcl_u = front_veh_real_x, car_leader_u

        else:
            car_leader_u = 30
            # fpoint_=[100,0,0]
            front_veh_real_x = 100
            # self.vcl_real_dis, self.vcl_u = front_veh_real_x, car_leader_u
            self.vcl_lat_dis = 3
            thita=0.0


        return front_veh_real_x, car_leader_u
    def check_collide(self,t_pre=2.0):
        r_self=self.Width/2
        vehs_concern=[item[0] for key,item in self.matched_static_path_veh.items() if item[0] and abs(key-self.lane_idx)<=1]

        if self.selected_path_id!=0:#后车也纳入进来
            if self.selected_path_id<=self.lane_num and self.matched_static_path_veh[self.selected_path_id][1] and self.selected_path_id!=self.lane_idx:
                vehs_concern.append(self.matched_static_path_veh[self.selected_path_id][1])
        def get_p_center(leader):#得到三圆法圆心
            x_pre_delta_ = leader['u'] * math.cos(leader['phi']) * t_pre
            y_pre_delta_ = leader['u'] * math.sin(leader['phi']) * t_pre

            # if leader['u']==0:leader_length=2*leader['Length']
            # else:leader_length=leader['Length']
            leader_length = leader['Length']
            P1 = [leader['x']-(leader_length-leader['Width'])/2*math.cos(leader['phi']) + x_pre_delta_,
                leader['y']-(leader_length-leader['Width'])/2*math.sin(leader['phi']) + y_pre_delta_]
            P2 = [leader['x'] + (leader_length-leader['Width']) / 2 * math.cos(leader['phi']) + x_pre_delta_,
                  leader['y'] + (leader_length-leader['Width']) / 2 * math.sin(leader['phi']) + y_pre_delta_]
            # P0 = [leader['x'] + x_pre_delta_,leader['y'] + y_pre_delta_]
            # P00=[leader['x'] ,leader['y'] ]
            P10=[leader['x']-(leader['Length']-leader['Width'])/2*math.cos(leader['phi'] ),
                leader['y']-(leader['Length']-leader['Width'])/2*math.sin(leader['phi']) ]
            P20 = [leader['x'] + (leader['Length'] - leader['Width']) / 2 * math.cos(leader['phi'] ),
                  leader['y'] + (leader['Length'] - leader['Width']) / 2 * math.sin(leader['phi']) ]

            return ([P10, P20], [P1,  P2])
        # if t_pre_>2:return False
        # else:
        # t_pre = 1.0
        x_pre_delta = self.u * math.cos(self.phi) * t_pre
        y_pre_delta = self.u * math.sin(self.phi) * t_pre
        pre_dis=self.u * math.cos(self.phi-self.lane_rad) * t_pre
        P00 = [self.x, self.y]
        P10 = [self.x - (self.Length - self.Width) / 2 * math.cos(self.phi),
               self.y - (self.Length - self.Width) / 2 * math.sin(self.phi)]
        P20 = [self.x + (self.Length - self.Width) / 2 * math.cos(self.phi),
               self.y + (self.Length - self.Width) / 2 * math.sin(self.phi)]
        P1 = [self.x - (self.Length - self.Width) / 2 * math.cos(self.phi) + x_pre_delta,
              self.y - (self.Length - self.Width) / 2 * math.sin(self.phi) + y_pre_delta]
        P2 = [self.x + (self.Length - self.Width) / 2 * math.cos(self.phi) + x_pre_delta,
              self.y + (self.Length - self.Width) / 2 * math.sin(self.phi) + y_pre_delta]
        P0 = [self.x + x_pre_delta, self.y + y_pre_delta]
        c_m=int((pre_dis-self.Length)/3)-1
        px=[self.x +(self.Length - self.Width)/2*math.cos(self.phi)+(i+1)*(x_pre_delta-self.Length*math.cos(self.phi))/c_m for i in range(c_m-1)]
        py=[self.y +(self.Length - self.Width)/2* math.sin(self.phi)+(i+1)*(y_pre_delta-self.Length*math.sin(self.phi))/c_m for i in range(c_m-1)]
        P_self = [P20,P1, P0, P2]
        for i in range(c_m-1):
            P_self.append([px[i],py[i]])

        P_self_0 = [P10, P00, P20]
        points_d={self.id:[P_self_0,P_self]}
        safe_dis=1.0
        lane_idx = self.lane_idx

        def get_collide_neb():
            P2_neb=[]
            P_neb=[[],[]]

            def get_new_point():
                P2_1=[self.x+self.u*t_pre*math.cos(self.lane_rad),self.y+self.u*t_pre*math.sin(self.lane_rad)]
                x = P2_1[0] - (lane_idx - i_) * self.d * math.sin(self.lane_rad)*2
                y = P2_1[1] + (lane_idx - i_) * self.d * math.cos(self.lane_rad)*2  # self.phi
                return {'x': x, 'y': y}
            for i in range(self.lane_num ):
                i_=i+1
                if abs(i_-lane_idx)>1 or i_==lane_idx:continue
                P2_neb.append(get_new_point())
            for j in range(len(P2_neb)):
                d= np.sqrt((P2_neb[j]['x']-P20[0])**2+(P2_neb[j]['y']-P20[1])**2)
                # d=15
                c_n=int(d/3)-1
                dx = P2_neb[j]['x'] - P20[0]
                dy = P2_neb[j]['y'] - P20[1]
                P_neb_x = [P20[0]+(inn+1)*dx/(c_n+1) for inn in range(c_n-1)]
                P_neb_y = [P20[1]+(inn+1)*dy/(c_n+1) for inn in range(c_n-1)]
                # P_neb[j].append([P2_neb[j]['x'],P2_neb[j]['y']])
                for i in range(c_n-1):
                    P_neb[j].append([P_neb_x[i], P_neb_y[i]])

            return P_neb

        P_neb=get_collide_neb()
        def get_safe_dis(P_self,P_veh):
            temp_list=[]
            for item1 in P_self:
                for item2 in P_veh:
                    dis = np.linalg.norm(np.array([item1[0] - item2[0], item1[1] - item2[1]]))
                    temp_list.append(dis)
            if temp_list:
                min_dis = min(temp_list)
            else:min_dis=1
            safe_dis = min_dis - r_veh - r_self
            safe_dis = np.clip(safe_dis, 0, 1)
            return safe_dis

        safe_dis_nb={}
        for i in range(1,self.lane_num+1):

            safe_dis_nb[i]=[]
        if lane_idx not in [1,self.lane_num]:
            for i in [1,self.lane_num]:
                veh=self.matched_static_path_veh[i][0]
                if not veh: continue
                dis = self.dis_to_link_end - veh['dis_to_link'] - 0.5 * (self.Length + veh['Length'])
                t_pre_ = dis / max(self.u - veh['u'] * math.cos(veh['phi'] - self.phi), 0.001)

                r_veh = veh['Width'] / 2
                if t_pre_ > 2:
                    ...
                else:
                    P_veh = get_p_center(veh)[1]
                    if i==1:ii=0
                    else:ii=1
                    safe_dis=get_safe_dis(P_neb[ii],P_veh)
                    safe_dis_nb[i].append(safe_dis)

            for ii in range(self.lane_num ):
                ii=ii+1
                if safe_dis_nb[ii]:
                    safe_dis_nb[ii]=[min(safe_dis_nb[ii])]
                else:safe_dis_nb[ii]=[1.]
        else:
            for i in range(1, self.lane_num + 1):
                if i>self.lane_num:continue
                safe_dis_nb[i] = [1.]


        print('safe_dis_nb:', safe_dis_nb)
        #两边的点
        for i in range(len(P_neb)):
            points_d[f'0_{i}']=[[],P_neb[i]]
        for leader in vehs_concern:

        # if leader:
            dis = self.dis_to_link_end - leader['dis_to_link']-0.5*(self.Length+leader['Length'])
            t_pre_ = dis / max(self.u - leader['u']*math.cos(leader['phi']-self.phi), 0.001)

            r_veh=leader['Width']/2
            if t_pre_>2:
                ...
            else:
                temp_result=get_p_center(leader)
                P_veh=temp_result[1]
                points_d[leader['id']]=temp_result
                safe_dis=get_safe_dis(P_self,P_veh)

                if safe_dis<=0.1:
                    print(leader['id'], safe_dis)
                    break

            print(leader['id'], safe_dis)

        return (safe_dis,points_d,safe_dis_nb)
    def get_lane_dict(self):
        lane_dict={}
        for i,item in enumerate(self.static_path.reference_lines):
            lane_dict[i+1]=item.lane_ids[0]
        return lane_dict


    def static_path_match_new(self):
        #1.静态路径的point，2.循环取每条路径的path_id,将id最后1位转为Int，3.构建字典
        #将字符串Lane_id转为数字1...n
        print('可拼接lines:',len(self.static_path.reference_lines[0].lane_ids))
        if self.map_style==1:
            lane_dict=self.get_lane_dict()
            self.lane_dict=lane_dict
            idx_temp=[k for k,v in lane_dict.items() if v==self.lane_id]
            # try:
            if len(idx_temp)<1:...
            else:
                self.lane_idx=idx_temp[0]
            print("lane_dict:", lane_dict, "lane_idx:", self.lane_idx)
            # except:
            #     self.lane_idx=list(lane_dict.keys())[0]
            #     print("lane_dict:", lane_dict, "lane_idx:", self.lane_idx)
        else:
            self.lane_idx = np.clip(int(self.lane_id[-1]),1,self.lane_num)
            lane_dict = self.get_lane_dict()
            self.lane_dict = lane_dict
        def path_raw():
            if self.map_style:
                static_path_raw = [(item.points, [k for k, v in lane_dict.items() if v == item.lane_ids[0]][0])
                                   for item in self.static_path.reference_lines]
            else:
                static_path_raw = [(self.interpolate_points(item.points[0],item.points[-1]), int(item.lane_ids[0][-1]))
                                   if len(item.points)<6 else (item.points,int(item.lane_ids[0][-1])) for
                                   item in self.static_path.reference_lines]
            return static_path_raw



                # print([len(item.lane_ids) for item in self.static_path.reference_lines])
        static_path_raw=path_raw()

        print('link所含路径条数:',[len(item.lane_ids) for item in self.static_path.reference_lines])
        point_num_list = [len(item.points) for item in self.static_path.reference_lines]
        print('路径点数:', point_num_list)

        print('路径第一个元素所含路径名称:',[item.lane_ids[0] for item in self.static_path.reference_lines])
        # t_path=static_path_raw[0][0]
        # t_path_=self.interpolate_reference_path(t_path)
        static_path_raw = [(self.interpolate_reference_path(item[0]),item[1]) for item in static_path_raw]
        t_path_=static_path_raw[0][0]
        b=min(40,len(t_path_)-1)
        self.curve_degree = self.cul_curve(b=b,path=t_path_)


        if True:
            self.get_static_path(static_path_raw)
            # for path_tuple in static_path_raw:
            #     if abs(self.lane_idx - int(path_tuple[1][-1]))>1 : continue  # 1号车道时，不需要评估3号车道路径，3号车道时，不需要1号车道路径
            #     if path_tuple[1].split('_')[0]!=self.lane_id.split('_')[0]:continue
            #
            #     self.matched_static_path[int(path_tuple[1][-1])] = path_tuple[0][: min(41, len(
            #         path_tuple[0]) )]
            #     self.matched_static_path_array[int(path_tuple[1][-1])] = self.out_static_path(self.matched_static_path[int(path_tuple[1][-1])])


    def interpolate_points(self,p1, p2, interval=0.5):  # 针对直线静态就只返回两点的情况。
        x1, y1 = p1.x,p1.y
        x2, y2 = p2.x,p2.y

        # 计算两点之间的欧式距离
        d = np.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)
        print('两点距离:',d)

        # 计算插值点的数量（不包括起点）
        n = int(d // interval)

        # 计算插值比例因子
        t_values = np.linspace(0, 1, n + 2)  # +2 是因为要包括起点和终点

        # 计算插值点坐标
        x_values = (1 - t_values) * x1 + t_values * x2
        y_values = (1 - t_values) * y1 + t_values * y2

        # 组合成坐标点列表
        interpolated_points = [Point(x, y) for x, y in zip(x_values, y_values)]

        return interpolated_points

    def interpolate_reference_path(self,points, target_length=20.0, spacing=0.5):
        """
        从给定参考点中截取前 target_length 米，并按 spacing 插值

        Args:
            points (np.ndarray): 原始参考点，形状为 (N, 2)，每行为 [x, y]
            target_length (float): 要截取的长度（米）
            spacing (float): 插值后的点间距（米）

        Returns:
            np.ndarray: 重新插值后的参考点，形状为 (M, 2)
        """
        points=np.array([[point.x,point.y] for point in points])
        # 计算每段的欧几里得距离
        diffs = np.diff(points, axis=0)
        segment_lengths = np.linalg.norm(diffs, axis=1)
        cumulative_lengths = np.insert(np.cumsum(segment_lengths), 0, 0.0)

        # 找到长度不超过 target_length 的最后一个点
        max_index = np.searchsorted(cumulative_lengths, target_length, side='right')

        if max_index >= len(points):
            max_index = len(points) - 1

        clipped_points = points[:max_index + 1]
        clipped_lengths = cumulative_lengths[:max_index + 1]

        # 如果刚好不到 target_length，向后插一个点保证刚好到达 target_length
        if clipped_lengths[-1] < target_length:
            last_seg_vec = points[max_index] - points[max_index - 1]
            last_seg_len = np.linalg.norm(last_seg_vec)
            remain = target_length - clipped_lengths[-1]
            new_point = points[max_index - 1] + last_seg_vec / last_seg_len * remain
            clipped_points = np.vstack([clipped_points, new_point])
            clipped_lengths = np.append(clipped_lengths, target_length)

        # 构建插值函数
        fx = interp1d(clipped_lengths, clipped_points[:, 0])
        fy = interp1d(clipped_lengths, clipped_points[:, 1])

        # 生成等间距的插值长度序列
        interp_distances = np.arange(0, target_length + spacing, spacing)
        interp_points = np.vstack([fx(interp_distances), fy(interp_distances)]).T

        return interp_points


    def get_static_path(self,static_path_raw):

        for path_tuple in static_path_raw:
            if self.position_type in ['lane','roundabout']:
                if not self.lane_id:...
                else:
                    if abs(self.lane_idx - path_tuple[1]) > 1: continue
            # if path_tuple[1].split('_')[0] != self.lane_id.split('_')[0]: continue

            self.matched_static_path[path_tuple[1]] = path_tuple[0][: min(41, len(path_tuple[0]))]

            self.matched_static_path_array[path_tuple[1]] = self.out_static_path(self.matched_static_path[path_tuple[1]])


    def out_static_path(self,path_raw):
        path,x_list,y_list=[[],[]],[],[]
        x_list = np.array([item[0] for item in path_raw])
        y_list = np.array([item[1] for item in path_raw])
        path[0],path[1]=x_list,y_list
        return path

    def is_LC_complete_ex(self):
        curr_idx = self.lane_idx
        if self.selected_path_id != curr_idx and self.old_lane_id == '': self.old_lane_id = curr_idx  # 有换道动机
        if curr_idx != self.old_lane_id and isinstance(self.old_lane_id, int):  # 实际换道后时间清零
            self.lane_change_times += 1
            self.old_lane_id = ''
    def eval_path(self,cof):
        J_value, val_safe_d, val_traffic_d = {}, {}, {}
        for i in range(1, self.lane_num + 1):
            if i>self.lane_num:continue
            J_value[i], val_traffic_d[i], val_safe_d[i] = 0, 0, 0
        for idx, path in self.matched_static_path_array.items():  #
            if idx>self.lane_num:continue
            val_safe = self.safe_evaluation(idx, self.matched_static_path_veh[idx])
            val_traffic = self.traffic_evaluation(self.matched_static_path_veh[idx])  # todo safe,<1时都归零，
            #经济性
            val_economy=self.economy_evaluation(idx,self.matched_static_path_veh[idx])
            #舒适性
            val_comfort=self.comfort_evaluation(idx,self.matched_static_path_veh[idx])
            val_array=np.array([val_safe,val_traffic,val_economy,val_comfort])
            J_value[idx], val_safe_d[idx], val_traffic_d[idx] = np.array(cof)@ val_array,val_safe,val_traffic
            try:
                print(f'idx:{idx},val_safe:{val_safe},val_traffic:{val_traffic},val_economy:{val_economy},val_comfort:{val_comfort}')  # todo condition,加一个累积时间1s,以后考虑相同激进系数，不同类别阈值
            except Exception as e:
                print(e)
        self.val_safe_d = val_safe_d
        self.val_traffic_d = val_traffic_d
        return J_value,val_safe_d,val_traffic_d
    def eval_function(self,cof):
        J_value,val_safe_d,val_traffic_d={},{},{}
        if self.lane_num>1:
            for i in range(1,self.lane_num+1):
                if i>self.lane_num:continue
                J_value[i],val_traffic_d[i],val_safe_d[i]=0,0,0
        else:J_value[self.lane_idx],val_traffic_d[self.lane_idx],val_safe_d[self.lane_idx]=0,0,0
        safe_base=0.65   #0.8
        curr_idx=self.lane_idx
        if len(self.matched_static_path_array) == 1 and self.lane_num>1:self.construct_cpath()
        def is_LC_complete():
            if self.J_max_id != curr_idx and self.old_lane_id == '':
                self.old_lane_id = curr_idx  #// 有换道动机
                self.LC_motiva_times+=1
                self.LC_lastV=self.u
                self.LC_lastTime=self.lane_change_time
            if curr_idx!=self.old_lane_id and isinstance(self.old_lane_id,int):#实际换道后时间清零
                self.LC_time = self.lane_change_time-self.LC_lastTime   #//换道时间
                self.lane_change_time = 0
                self.lc_tag = False
                self.lane_change_times += 1
                self.old_lane_id = ''
                self.LC_deltaV=self.u-self.LC_lastV     #//换道后速度变化


        def check_id_safe():
            ii_l = []
            for i,v in val_safe_d.items():
                # ii = i + 1
                if i == curr_idx:ii_l.append(i)
                elif v < safe_base: continue
                elif self.safe_dis_nb[i][0] < 1: continue
                else:ii_l.append(i)

            print('最后安全的车道：', ii_l)
            return ii_l
        def  LC_safe_judge():
            for idx, path in self.matched_static_path_array.items():  # 风险评估
                if idx>self.lane_num:continue
                val_safe_d[idx] = self.safe_evaluation(idx, self.matched_static_path_veh[idx])

            # if self.lane_change_time<20:
            #     print('lc_tag:',self.lc_tag)
            #     self.selected_path_id = self.J_max_id
            if self.J_max_id in list(val_safe_d.keys()):
                if val_safe_d[self.J_max_id] < safe_base and isinstance(self.old_lane_id,int) and val_safe_d[self.J_max_id]<=val_safe_d[self.old_lane_id]:
                    self.selected_path_id=self.old_lane_id #换道不安全，不换道
                elif val_safe_d[curr_idx] < safe_base : #todo test
                    self.selected_path_id = max(val_safe_d, key=lambda k: val_safe_d[k]) if val_safe_d[self.J_max_id] != val_safe_d[curr_idx] else self.J_max_id

                    print('max_id:',self.selected_path_id,'self.max_id:',self.J_max_id)
                else:

                    if curr_idx==2:
                        ii_l=check_id_safe()
                        if self.selected_path_id not in ii_l:
                            self.selected_path_id = self.old_lane_id
                    else: #todo test
                        self.selected_path_id = max(val_safe_d, key=lambda k: val_safe_d[k])


            else:self.selected_path_id=self.old_lane_id
            self.val_safe_d=val_safe_d
            # self.val_traffic_d = {1:0,2:0,3:0}
        is_LC_complete()  # 是否换道
        if self.lane_change_times==0 or self.lane_change_time>20 :#换道后，time置为0，不评估静态路径，每次time累加1，到20以后再评估静态路径
            J_value,val_safe_d,val_traffic_d=self.eval_path(cof)
            # J_value_=copy.deepcopy(J_value)
            J_value_={}
            # if self.safe_dis < 1: J_value[curr_idx]=(0.7+0.3*self.safe_dis)*J_value[curr_idx]
            for key,item in J_value.items():
                if val_safe_d[key]>safe_base:
                    J_value_[key]=item
            if J_value_:
                J_max_id = max(list(J_value_.keys()), key=lambda index: J_value_[index] )
                if curr_idx not in [1,self.lane_num]:
                    ii_l=check_id_safe()
                    if J_max_id in ii_l:
                        ...
                    else:
                        J_max_id=max(ii_l, key=lambda i: J_value[i])

            else:J_max_id=curr_idx

            e_delta=(1-self.driver_nou)*0.15+0.1    #激进驾驶员也需要添加阈值,0.15
            # if self.selected_path_id != 0:
            #     if (J_value[J_max_id] - J_value[self.selected_path_id])/(J_value[self.selected_path_id]+0.01) > 0.1:...
            #     else:J_max_id=self.selected_path_id
            # assert len(J_value)>=2,f'评估值{J_value}'
            self.J_max_id = J_max_id

            if (J_value[J_max_id] - J_value[curr_idx]) / (J_value[curr_idx]+0.01) > e_delta :#0.3，换道效益提高阈值

                if not self.lc_tag and self.lane_change_times == 0:
                    self.selected_path_id = curr_idx
                    # self.selected_path_id = J_max_id
                    # tag=True
                    self.LC_desir_time += 1
                else:self.LC_desir_time+=1
                if self.LC_desir_time>10:
                    self.selected_path_id = J_max_id    #10
                    self.lc_tag=True
                    self.LC_desir_time = 0
                else:
                    if val_safe_d[curr_idx]<0.8:
                        self.selected_path_id = J_max_id
                        self.lc_tag = True
                        self.LC_desir_time = 0
                        self.selected_path_id = J_max_id #todo　导致车辆选择的车道从3到1，判断选择的最大比之前选择的好多少，好很多可以换
            elif self.lc_tag and self.selected_path_id!=curr_idx:
                ...
                print('选择的车道：',self.selected_path_id)
            else:
                # if J_max_id !=self.lane_idx:
                self.LC_desir_time = 0
                if self.lane_change_times == 0: self.selected_path_id = curr_idx

        else:LC_safe_judge()

        if self.lane_num==1:self.selected_path_id=1
        print(f'评估函数值{J_value}，安全评估值：{val_safe_d}，选择静态路径索引{self.selected_path_id}，'
              f'lane_change_time:{self.lane_change_time}，换道次数：{self.lane_change_times},'
              f'效益提升累计时间：{self.LC_desir_time},lc_tag:{self.lc_tag}')
        return {'J_value':J_value,'val_safe':val_safe_d,'val_traffic':val_traffic_d,'lane_change_times':self.lane_change_times}

    def eval_function_junc(self):
        # def get_short_path_idx():
        #     point_num = []
        #     point_minum_idx = 0
        #     for i, item in enumerate(self.static_path.reference_lines):
        #         point_num.append(sum(item.lane_idxes))
        #         if sum(item.lane_idxes) <= min(point_num):
        #             point_minum_idx = i + 1
        #     if point_num[point_minum_idx-1]==np.mean(point_num):
        #         self.short_path_idx = self.lane_idx
        #     else:self.short_path_idx=point_minum_idx
        #     print("路径点数列表：",point_num,"最短路径是：",point_minum_idx)
        #     return point_minum_idx

        def get_short_path_idx():
            # 计算每条路径的点数（假设 lane_idxes 是列表，点数为元素个数或总和？根据例子[60,60]推测是总和）
            point_num = [sum(item.lane_idxes) for item in self.static_path.reference_lines]
            min_points = min(point_num)

            # 找到所有点数等于最小值的路径索引（0-based）
            candidates = [i for i, num in enumerate(point_num) if num == min_points]

            current_idx = self.lane_idx - 1  # 当前车道转为0-based

            # 优先1：当前车道本身就是最短路径之一
            if current_idx in candidates:
                chosen_idx = current_idx
            else:
                # 优先2：从候选中找出与当前车道相邻（差1）的索引
                adjacent = [c for c in candidates if abs(c - current_idx) == 1]
                if adjacent:
                    # 如果有多个相邻（如当前车道2，候选1和3），这里选择第一个（即车道编号更小的）
                    chosen_idx = adjacent[0]
                else:
                    # 没有相邻时，默认选第一个最短路径
                    chosen_idx = candidates[0]

            # 转为1-based并存储
            self.short_path_idx = chosen_idx + 1
            print("路径点数列表：", point_num, "最短路径是：", self.short_path_idx)
            return self.short_path_idx

        collide=False
        J_value, val_safe_d, val_traffic_d = {}, {}, {}
        J_value_junc={}
        risk_list,id_list,direction_list=[],[],[]
        for i in range(1, self.lane_num + 1):
            if i>self.lane_num:continue
            J_value[i], val_traffic_d[i], val_safe_d[i],J_value_junc[i] = 0, 0, 0,(False,100)
        def compute_relative_motion(ego_pos,ego_vel,ego_r,other_pos,other_vel,other_r):
            r=np.array(other_pos)-np.array(ego_pos)
            v_rel=np.array(other_vel)-np.array(ego_vel)
            dot_product=np.dot(v_rel,r)
            v_AB_norm2 = np.dot(v_rel, v_rel)  # ||v_AB||^2

            if v_AB_norm2 == 0:
                # 速度相同，保持相对静止，直接计算初始距离
                current_gap = np.linalg.norm(r)-(ego_r + other_r)
                return current_gap

            # 计算最短距离对应的时间 t*
            t_star = -np.dot(r, v_rel) / v_AB_norm2

            if t_star < 0:
                # 最近时刻在过去，说明已经远离
                current_gap = np.linalg.norm(r) - (ego_r + other_r)
                return current_gap

            # 计算最小距离
            d_min = np.linalg.norm(r + t_star * v_rel)

            return d_min - (ego_r + other_r)



        ego_pos = [self.x, self.y]
        ego_vel = [self.u*math.cos(self.phi), self.u*math.sin(self.phi)]
        ego_r=0.5*self.Width

        def eval_path_junc(ego_phi):
            # print('ego_phi:',ego_phi,'phi:',self.phi)
            collide_l, dist_l = [], []
            for veh in self.nearest_vehs:
                if veh['id'] not in risk_vehIds:continue
                else:
                    collide0 = self.rollout(ego_phi, veh, t=0.0)
                    collide1 = self.rollout(ego_phi,veh, t=1.0)
                    collide2 = self.rollout(ego_phi,veh,t=2.0)
                    dist = np.min([collide0[1],collide1[1], collide2[1]])
                    collide = collide1[0] and collide2[0] and dist<3.0

                    collide_l.append(collide)
                    dist_l.append(dist)
            collide_f= True in collide_l
            if len(dist_l)>0:
                dist_f=np.mean(dist_l)
            else:dist_f=100.
            return (collide_f,dist_f)

        def select_optimal_path(
                j_value_junc: Dict[int, Tuple[bool, float]],
                shortest_path_input,
                safety_threshold: float = 3.0
        ) -> Optional[int]:
            """
            根据碰撞状态和安全距离选择最优路径。

            逻辑优先级:
            1. 【绝对安全】优先排除所有会发生碰撞 (True) 的路径。
            2. 【安全距离】在安全路径中，如果所有距离都 > threshold，选最短路径；否则选安全距离最大的。
            3. 【紧急避险】如果没有一条路径是安全的（全碰撞），则选择安全距离最大（碰撞程度最小）的路径。

            参数:
                j_value_junc: 字典 {path_id: (is_collision, safe_distance)}
                get_short_path_idx: 获取最短路径 ID 的函数
                safety_threshold: 安全距离阈值 (默认 3.0 米)

            返回:
                selected_path_id: 选中的路径 ID，如果没有可用路径返回 None
            """
            if not j_value_junc:
                print("警告：路径字典为空")
                return None

            # 1. 将路径分为“安全”和“危险”两组
            # is_collision 为 False 表示安全
            safe_paths = {
                pid: data for pid, data in j_value_junc.items()
                if data[0] == False
            }

            selected_id = None

            # 2. 处理最短路径输入 (兼容 int 和 callable)
            if callable(shortest_path_input):
                # 如果是函数，则调用它
                default_shortest_id = shortest_path_input()
            else:
                # 如果已经是整数，直接使用
                default_shortest_id = shortest_path_input

            # 2. 分支逻辑
            if safe_paths:
                # --- 情况 A: 存在安全路径 ---
                # 检查所有安全路径的距离是否都大于阈值
                all_safe_enough = all(data[1] > safety_threshold for data in safe_paths.values())

                if all_safe_enough:
                    # 2.1 都安全且距离足够 -> 尝试选择最短路径
                    candidate_id = default_shortest_id
                    # 【重要安全检查】确保最短路径本身也是安全的
                    if candidate_id in safe_paths:
                        selected_id = candidate_id
                    else:
                        # 如果最短路径不安全（虽然理论上 safe_paths 里都是安全的，但以防 get_short_path_idx 返回不在字典里的值）
                        # 降级处理：选安全路径中距离最大的
                        selected_id = max(safe_paths, key=lambda k: safe_paths[k][1])
                        print(f"提示：最短路径 {candidate_id} 不在安全候选集中，已切换为最大安全距离路径 {selected_id}")
                else:
                    # 2.2 有安全路径但距离不足 (<= 3m) -> 选择安全距离最大的
                    selected_id = max(safe_paths, key=lambda k: safe_paths[k][1])

            else:
                # --- 情况 B: 没有安全路径 (所有路径都会碰撞) ---
                # 紧急避险：选择安全距离最大（即碰撞风险最小/穿透深度最浅）的路径
                selected_id = max(j_value_junc, key=lambda k: j_value_junc[k][1])
                print(f"警告：所有路径均存在碰撞风险，已选择风险最小路径 {selected_id}")

            return selected_id
        error=0.0
        if self.nearest_vehs:
            for veh in self.nearest_vehs:
                other_pos=[veh['x'],veh['y']]
                other_vel=[veh['u']*math.cos(veh['phi']),veh['u']*math.sin(veh['phi'])]
                other_r=0.5*veh['Width']
                d_min=compute_relative_motion(ego_pos,ego_vel,ego_r,other_pos,other_vel,other_r)
                dis_cal=np.linalg.norm(np.array(ego_pos) - np.array(other_pos))-(ego_r+other_r)
                # risk_list.append(d_min)
                # id_list.append(veh['id'])
                rel_speed=self.u*math.cos(self.phi)-veh['u']*math.cos(veh['phi'])
                x_,y_=world_to_self_car(veh['x'],veh['y'],self.x,self.y,self.phi)[:2]
                if x_<0:error=10.0

                # 同向/对向
                angle_diff = abs((veh['phi'] - self.phi + np.pi) % (2 * np.pi) - np.pi)

                if angle_diff < np.pi / 4:
                    direction = "同向"
                    if x_>0:
                        direction_val='SL'#前车
                    else:direction_val='SF'#后车
                elif angle_diff > 3 * np.pi / 4:
                    direction = "对向"
                    if abs(y_) > self.Width + veh['Width'] + 1:
                        error=10.0
                        direction_val='RS'
                    else:
                        direction_val = 'RD'#危险

                else:
                    direction = "交叉"
                    direction_val='CS'
                print(direction)
                direction_list.append(direction_val)
                # 计算加权风险分数（分数越低越危险）
                ttc_ = d_min / max(rel_speed, 0.01)
                ttc_ = np.clip(ttc_,0.0,10.0)
                # y_dis =  3 两车的横向距离
                risk_score = d_min * 0.1 + dis_cal * 1.0+ttc_*0.1+error  # d_min 权重 1.0, dis_cal 权重 0.1

                print(f"d_min:{d_min},dis_cal:{dis_cal},ttc_:{ttc_}")

                risk_list.append(risk_score)
                id_list.append(veh['id'])

            # risk_tuple_=[item for item in zip(risk_list,id_list) if item[0]<0]
            risk_tuple_ = list(zip(risk_list, id_list,direction_list))
            risk_tuple=sorted(risk_tuple_, key=lambda x: x[0])[:3]
            print('风险车辆：',risk_tuple)
            self.risk_vehIds=risk_vehIds=[item[1] for item in risk_tuple]
            if risk_vehIds:self.risk_veh_id=risk_vehIds[0]
            else:self.risk_veh_id=""

            for i,path in enumerate(self.static_path.reference_lines):
                if len(path.points)<6:path_point=self.interpolate_points(path.points[0],path.points[-1])
                else:path_point=path.points
                # try:
                ego_phi=math.atan2((path_point[4].y-self.y),(path_point[4].x-self.x))
                print(f"ego_phi:{ego_phi},phi:{self.phi}")#ego_phi是对应不同的静态路径，朝向角不同
                J_value_junc[i + 1] = eval_path_junc(ego_phi)
                # except:J_value_junc[i + 1] = (False,100)


            # valid_keys=[k for k in J_value_junc if not math.isnan(J_value_junc[k][1])]
            # max_key = max(valid_keys, key=lambda k: J_value_junc[k][1]) if valid_keys else None
            # self.selected_path_id = max_key if max_key else self.selected_path_id

            # max_key= max(J_value_junc, key=lambda k: J_value_junc[k][1])
            # if True in [val[0] for val in J_value_junc.values()]:
            #     self.selected_path_id = get_short_path_idx()
            # else:
            #     self.selected_path_id=max_key

            self.selected_path_id = select_optimal_path(
                j_value_junc=J_value_junc,
                shortest_path_input=get_short_path_idx(),
                safety_threshold=3.0
            )
        else:
            if self.short_path_idx==0:
                self.selected_path_id=get_short_path_idx()
            print("最短路径为：",self.selected_path_id)


        print('j_value_junc:',J_value_junc)

        self.J_value_junc=J_value_junc
        return {'J_value':J_value,'J_value_junc':J_value_junc,'val_safe':val_safe_d,'val_traffic':val_traffic_d,
                'lane_change_times':self.lane_change_times}

    def rollout(self,ego_phi,veh,t=1.0):

        def calculate_rectangle_point(x,y,length,width,angle_rad):
            half_l=length/2
            half_w=width/2
            relative_coords=[
                (-half_l,-half_w), #左下角
                (-half_l, half_w),  #左上角
                (half_l, half_w),   #右上角
                (half_l, -half_w),  #右下角
            ]
            rotation_matrix=np.array([
                [np.cos(angle_rad),-np.sin(angle_rad)],
                [np.sin(angle_rad), np.cos(angle_rad)]
            ])
            vertices=[]
            for x_rel,y_rel in relative_coords:
                rotated=np.dot(rotation_matrix,[x_rel,y_rel])
                vertices.append((x+rotated[0],y+rotated[1]))
            return vertices


        # t=1
        new_x = self.x + self.u * math.cos(ego_phi) * t
        new_y = self.y + self.u * math.sin(ego_phi) * t

        veh_newx = veh['x'] + veh['u']*math.cos(veh['phi']) * t
        veh_newy = veh['y'] + veh['u']*math.sin(veh['phi']) * t

        rect_ego = Polygon(calculate_rectangle_point(new_x,new_y,self.Length,self.Width,ego_phi))
        rect_veh = Polygon(calculate_rectangle_point(veh_newx,veh_newy,veh['Length'],veh['Width'],veh['phi']))
        dist=rect_ego.distance(rect_veh)
        if rect_ego.intersects(rect_veh):
            return (True,dist)
        else:
            return (False,dist)



    def get_veh_info_from_traffic(self,veh_id)->dict:
        # vehs_same_link = [item for item in self.all_veh_info if list(item.values())[0].segment_id == self.segment_id]
        assert len(list(filter(lambda d: list(d.keys())[0] == veh_id, self.all_veh_info)))==1,'{},{},{}'.format(veh_id,len(self.all_veh_info),list(filter(lambda d: list(d.keys())[0] == veh_id, self.all_veh_info)))
        veh_info = list(filter(lambda d: list(d.keys())[0] == veh_id, self.all_veh_info))[0]
        veh_posInfo=list(veh_info.values())[0][0]
        veh_movInfo = list(veh_info.values())[0][1]
        veh_baseInfo = list(veh_info.values())[0][2].base_info
        x = veh_posInfo.point.x
        y = veh_posInfo.point.y
        phi = veh_posInfo.phi
        u = veh_movInfo.u #
        v = veh_movInfo.v  #
        lon_acc = veh_movInfo.u_acc #
        lane_id = veh_posInfo.lane_id
        link_id = veh_posInfo.link_id
        dis_to_link = veh_posInfo.dis_to_lane_end
        Length = veh_baseInfo.length #
        Width = veh_baseInfo.width #
        position_type=veh_posInfo.position_type
        return dict(id=veh_id,x=x,y=y,lane_id=lane_id,link_id=link_id,dis_to_link=dis_to_link,Length=Length,Width=Width,phi= phi,u=u,v=v,lon_acc= lon_acc,position_type= position_type)


    def gen_new_static_path(self, path, target_v, target_phi,y_bias):#todo 加一个横向偏置
        path.append(target_phi * np.ones(41))
        # path.append(target_v * np.ones(41))
        path.append([self.u+i*(target_v-self.u)/40 for i in range(41)])
        self.center_line_y=np.mean(path[1][:10])
        path[1]=path[1]+(self.bias_lat if y_bias==0 else y_bias)
        print(f'bias_lat:{self.bias_lat:.3f}') if y_bias==0 else print(f'异常偏置:{y_bias:.3f}')
        return path

    def add_phi_to_path(self, path):
        def XY2Phi(xs, ys):
            phis = []
            if len(xs) >= 2:
                # 计算第一个phi
                phi0 = np.arctan2(ys[1] - ys[0], xs[1] - xs[0])
                phis.append(phi0)

                # 计算剩余的phi
                for i in range(1, len(xs)):
                    phi_tmp = np.arctan2(ys[i] - ys[i - 1], xs[i] - xs[i - 1])
                    phis.append(phi_tmp)
            else:
                phis = [0] * len(xs)
            return phis

        xs = path[0]
        ys = path[1]
        phis = XY2Phi(xs, ys)
        path.append(phis)
        path.append([self.u + i * (self.v_A - self.u) / 40 for i in range(41)])
        self.center_line_y = np.mean(path[1][:10])
        path[1] = ys + (self.bias_lat if self.y_bias == 0 else self.y_bias)
        print(f'bias_lat:{self.bias_lat:.3f}') if self.y_bias == 0 else print(f'异常偏置:{self.y_bias:.3f}')
        return path

    #todo 在matlab中测试phi的值
    def pid_controler(self,static_paths):
        # spn=1
        #预瞄
        ly=0.2*self.u+5
        spn=int(ly/0.5)
        y_condition = False
        y_dis=0.0
        thita=0.0
        vcl_real_dis_list,leader_u_list,y_condition_list,y_dis_list,thita_list = [],[],[],[],[]
        if len(static_paths[0])>spn:
            ref_point=[static_paths[0][spn],static_paths[1][spn],static_paths[2][spn]]
            self.ref_x = ref_point[0]
            self.ref_y = ref_point[1]
            self.ref_phi = ref_point[2]
            self.ref_u = static_paths[3][-1]
            if self.position_type in ['lane','roundabout'] and self.lane_id !='':
                car_leader = self.matched_static_path_veh[min(self.lane_idx,self.lane_num)][0]
                dis_list=[]
                if 0 < self.dis_to_next_junction < 10:
                    junc_veh = list(map(lambda x: x if x['lane_id'] == '' else '', self.nearest_vehs))
                    junc_veh = [item for item in junc_veh if item!='']
                    ego_pos=[self.x,self.y]
                    nearesst_junc_vehs=[]

                    for veh in junc_veh:
                        other_pos=[veh['x'],veh['y']]
                        dis=np.linalg.norm(np.array(ego_pos) - np.array(other_pos))
                        dis_list.append(dis)
                        nearesst_junc_vehs=sorted(list(zip(junc_veh,dis_list)),key=lambda x: x[1])
                    j_veh= ()

                    if len(nearesst_junc_vehs)>=1:
                        j_veh = nearesst_junc_vehs[0]
                    try:
                        if not car_leader and j_veh:
                            print("存在交叉口前车：",j_veh[0]['id'],"距离：",j_veh[1])
                            # car_leader=self.get_veh_info_from_traffic(j_veh)
                            car_leader=j_veh[0]

                    except:
                        ...
                front_veh_real_x, car_leader_u = self.get_block_info(car_leader)
                self.vcl_real_dis, self.vcl_u = front_veh_real_x, car_leader_u
                if car_leader:self.thita = car_leader['phi'] - self.phi
                print(f'前车纵向距离：{self.vcl_real_dis},横向距离：{self.vcl_lat_dis},前车速度：{self.vcl_u}')

            else:

                # if self.risk_veh_id:

                if len(self.risk_vehIds)>0:
                    for risk_veh in self.risk_vehIds:
                        try:
                            risk_veh=self.get_veh_info_from_traffic(risk_veh)
                            print('risk_vehIds:',self.risk_vehIds)
                            veh_x=risk_veh['x']
                            veh_y=risk_veh['y']
                            veh_phi=risk_veh['phi']
                            veh_u=risk_veh['u']
                            x_,y_=world_to_self_car(veh_x,veh_y,self.x,self.y,self.phi)[:2]
                            front_veh_real_x = x_ if x_>0 else 100
                            car_leader_u = veh_u*math.cos(veh_phi)
                            thita = veh_phi - self.phi
                            y_dis = abs(y_) - 0.5 * (self.Width + risk_veh['Width']*math.cos(thita)+risk_veh['Length']*math.sin(thita))
                            y_condition=y_dis< 0.5 and x_>0 #只考虑前车
                            vcl_real_dis=front_veh_real_x-0.5*(self.Length+risk_veh['Length'])
                            # if self.position_type=="junction":
                            if x_>0:
                                vcl_real_dis= calc_vehicle_min_distance_simple(
                                veh_x, veh_y, veh_phi, risk_veh['Length'], risk_veh['Width'],
                                self.x, self.y, self.phi, self.Length, self.Width  )
                            else:
                                vcl_real_dis = calc_vehicle_min_distance_simple(
                                    veh_x, veh_y, veh_phi, risk_veh['Length'], risk_veh['Width'],
                                    self.x, self.y, self.phi, self.Length, self.Width)
                                cof = 4.0
                                if vcl_real_dis > 5.0:
                                    vcl_real_dis = cof * vcl_real_dis
                                else:
                                    vcl_real_dis = 0.5 * cof * vcl_real_dis

                        except:
                            vcl_real_dis = front_veh_real_x = 100
                            car_leader_u = 30
                        vcl_real_dis_list.append(vcl_real_dis)
                        leader_u_list.append(car_leader_u)
                        y_condition_list.append(y_condition)
                        y_dis_list.append(y_dis)
                        thita_list.append(thita)

                else:
                    front_veh_real_x=100
                    car_leader_u=30
                    vcl_real_dis_list=[front_veh_real_x]
                    leader_u_list=[car_leader_u]
                    y_condition_list=[False]
                    y_dis_list.append(0.0)
                    thita_list.append(0.0)


            # target_v=self.target_v if front_veh_real_x>10 else car_leader_u
            #todo test 0805
            # ===================
            TTC_list, THW_list = [], []
            if self.position_type=="junction":
                for dis,u,yc,thita in list(zip(vcl_real_dis_list,leader_u_list,y_condition_list,thita_list)):
                    if yc:
                        TTC = dis / (max(self.u - u*math.cos(thita), 0.001))
                        THW = dis / max(self.u,0.001)
                        THW = np.clip(THW,0,100)
                        TTC = np.clip(TTC, 0, 100)
                    else:TTC,THW=100.0,100.0
                    TTC_list.append(TTC)
                    THW_list.append(THW)
                self.TTC=min(TTC_list)
                self.THW=min(THW_list)
                idx=min(range(len(TTC_list)), key=TTC_list.__getitem__)
                if len(self.risk_vehIds)>0:
                    print(f'风险最大的车为：{self.risk_vehIds[idx]}')
                else:...
                self.vcl_u=leader_u_list[idx]
                self.vcl_real_dis=vcl_real_dis_list[idx]
                y_condition=y_condition_list[idx]
                y_dis=y_dis_list[idx]
                self.thita=thita_list[idx]
            else:
                TTC = self.vcl_real_dis / (max(self.u  - self.vcl_u* math.cos(self.thita), 0.001))
                THW = self.vcl_real_dis / max(self.u,0.001)
                self.THW = np.clip(THW, 0, 100)
                self.TTC = np.clip(TTC, 0, 100)

            print(f"THW:{self.THW} ,THW_list:{THW_list}, TTC:{self.TTC},TTC_list:{TTC_list},condition_list:{y_condition_list}")
            if self.position_type=='junction':
                alpha=0.2
            else:
                alpha=np.clip(math.exp(1-self.THW/(2.5-self.driver_nou)),0,1)
            if self.vcl_real_dis>30:alpha=0
            target_v=alpha*max(self.vcl_real_dis/10-1,0)*self.vcl_u+(1-alpha)*self.v_A #self.ref_u
            # if self.THW > 2.5 - self.driver_nou and target_v<car_leader_u:target_v=car_leader_u+0.5
            print(f'target_v:{target_v:.3f},ref_u:{self.ref_u:.3f},alpha:{alpha},safe_dis:{self.safe_dis},thita:{self.thita}')
            cof=1.0
            if self.position_type =="junction":
                if (self.vcl_real_dis < 3.0 or self.TTC<2) and y_condition:
                    self.is_danger = True
                else:
                    self.is_danger = False
                print(f"危险条件判断：y_condition:{y_condition},y_dis:{y_dis}")

            else:
                if self.selected_path_id == self.lane_idx:  # todo test
                    if self.THW < 2.5 - self.driver_nou or self.vcl_real_dis < 5.0 or self.TTC < 2 - self.driver_nou / 2:
                        self.is_danger = True  # todo test
                        self.safe_time = 0
                    # if self.val_safe_d[self.selected_path_id] < 0.5 and self.lane_idx != self.selected_path_id:
                    #     self.is_danger=True
                    if self.THW > 3 - self.driver_nou or self.TTC > 2:
                        self.safe_time += 1
                        if self.safe_time >= 4:
                            self.is_danger = False
                            print("环境安全")
                    cof = self.safe_dis ** 2
                    print("安全时间：", self.safe_time)
                else:
                    if self.mobil_enabled:
                        self.is_danger = False if self.mobil_lc else True
                    else:

                        val_safe_condition = False if self.lane_num == 1 else self.val_safe_d[self.selected_path_id] < 0.5
                        if val_safe_condition or self.vcl_real_dis < 3.0 or y_condition:
                            self.is_danger = True
                        else:
                            self.is_danger = False
                        print(f"危险条件判断：val_safe_condition:{val_safe_condition};y_condition:{y_condition}")

                # target_v=min(8.3,self.v_A) #todo test 0805

            # if self.junction_id!="" and car_leader_u==0 and not self.is_danger:
            #     target_v=np.clip(target_v,2,5)

            print(f"是否危险：{self.is_danger},前车距离:{self.vcl_real_dis:.2f},"
                  f"前车速度:{self.vcl_u:.2f}")
            if self.is_danger or (self.vcl_real_dis < 3.0 and False) or self.safe_dis<1:
                self.ref_u=0

            # else:self.ref_u=target_v

            if self.J_value_junc and self.position_type=="junction":
                if self.J_value_junc[self.selected_path_id][0]:
                    self.ref_u = 0
                    print(f"是否碰撞：{self.J_value_junc[self.selected_path_id][0]}")
                # else:self.ref_u=target_v
            # =======================

            target_v=np.clip(target_v,0, self.ref_u)*cof

            # if self.position_type == "junction" and car_leader_u==0 and not self.is_danger:
            #     target_v=np.clip(target_v,2,5)

            print("期望速度:", target_v)
            ref_point_=world_to_self_car(ref_point[0],ref_point[1],self.x, self.y,self.phi)
            ref_point_[2] = (self.lane_rad - self.phi+math.pi)%(2*math.pi)-math.pi
            ref_point_ = np.append(ref_point_, target_v)
            print('ref_old:',ref_point,'ref_new:',ref_point_)
            w = abs(self.phi - self.phi_last)
            self.controller.update_values(0,0,0,self.u,self.v,w)
            acc,steer=self.controller.follow_path(ref_point_)
            self.accel_raw=copy.deepcopy(acc)
            self.steer_raw=copy.deepcopy(steer)
            acc=np.clip(acc,-7.,2.0)
            steer=np.clip(steer,-0.4,0.4)
            new_phi = self.new_phi = (self.phi - self.lane_rad+math.pi)%(2*math.pi)-math.pi
            control_bound: tuple = ((-0.4, -7.0), (0.4, min(self.max_acc, 2.0)))
            ped_block = self.get_block_ped()
            if self.position_type in ['lane','roundabout'] and self.lane_id !='':
                # lc_conditon, dis_condition, dis_condition_f = self.LC_condition(front_veh_real_x, car_leader_u,
                #                                                                 thw_range)

                steer = self.steer_bound(steer, ref_point_, front_veh_real_x, new_phi, control_bound)
            # accel = acc
                accel = self.acc_bound(acc, front_veh_real_x, car_leader_u, new_phi)

                if self.i_beha!=10:accel=np.clip(accel,-(4.0+self.driver_nou*4),1.5+0.5*self.driver_nou)
            else:
                # steer = np.clip(steer, -0.15, 0.15)
                steer = self.steer_bound(steer, ref_point_, front_veh_real_x, new_phi, control_bound)

                accel=np.clip(acc,-(4.0+self.driver_nou*4),1.+0.5*self.driver_nou)
            # if self.i_beha > 0:steer=np.clip(1.5*steer,-0.4,0.4)

            self.pre_acc = accel
            self.pre_steer = steer

            return [accel,steer]
        else:
            return [min(self.pre_acc,0.0),min(self.pre_steer,0.0)]


    def LQR_controler(self):
        ...
    def ccbf_controler_G(self, static_paths):
        if abs(self.lane_rad - 2 * math.pi) * 180 / math.pi < 0.2 or abs(
            self.lane_rad) * 180 / math.pi < 0.2: self.lane_rad = 0

        w = abs(self.phi - self.phi_last)
        self.phi_last = self.phi

        obstacles = self.select_csf_obstacles_G()

        obstacle1 = Obstacle(obstacles[0])
        self.controller.set_obstacle(obstacle1)
        # obstacle2 = Obstacle(obstacles[1])
        # self.controller.set_obstacle(obstacle2)
        # obstacle3 = Obstacle(obstacles[2])
        # self.controller.set_obstacle(obstacle3)
        # obstacle4 = Obstacle(obstacles[3])
        # self.controller.set_obstacle(obstacle4)

        # update ego vehicle's current states
        self.controller.update_values(self.x, self.y, self.phi, self.u, self.v, w)

        spn = 0  # 10

        ref_point = [static_paths[0][spn], static_paths[1][spn], static_paths[2][5]]

        self.ref_x = ref_point[0]
        self.ref_y = ref_point[1]
        self.ref_phi = ref_point[2]
        self.ref_u = static_paths[3][-1]

        # self.v_A = self.controller.collision_avoidance(self.v_A)
        self.controller.update_desired_speed(self.u, self.v_A, 1)

        dot_x = self.controller._desired_speed * np.cos(ref_point[2])
        dot_y = self.controller._desired_speed * np.sin(ref_point[2])
        dot_phi = 0

        self.controller.update_reference_point(ref_point[0], ref_point[1], ref_point[2], dot_x, dot_y, dot_phi)
        # _, _ = self.controller.get_tracking_control_law()
        # self.controller.get_integrated_control_law()
        # self.controller.get_cbfqp_control_law()
        self.controller.get_hocbf_qp_solution()
        accel = self.controller.throttle  # acceleration
        steer = self.controller.steer  # steering angle

        control_bound: tuple = ((-0.4, -7.0), (
        0.4, min(self.max_acc, 2.0)))  # lower bound -0.4（右转向22度）,-7 为车辆的一般减速度    # upper bound 0.4（左转向22度）， 2.5
        accel = np.clip(accel, control_bound[0][1], control_bound[1][1])
        steer = np.clip(steer, control_bound[0][0], control_bound[1][0])
        self.accel_raw = copy.deepcopy(accel)
        self.steer_raw = copy.deepcopy(steer)

        steer = float(steer)
        accel = float(accel)
        assert isinstance(steer, float), f'steer:{steer}'
        assert isinstance(accel, float), f'accel:{accel}'

        self.controller.acc_lon_pre = accel
        return [accel, steer]

    def ccbf_controler(self,static_paths):
        if abs(self.lane_rad - 2 * math.pi) * 180 / math.pi < 0.2 or abs(self.lane_rad) * 180 / math.pi < 0.2:self.lane_rad = 0
        new_phi =self.new_phi= (self.phi - self.lane_rad+math.pi)%(2*math.pi)-math.pi
        print(f"new_phi:{new_phi:.2f},世界坐标phi:{self.phi:.2f},道路朝向:{self.lane_rad:.2f}")
        if self.position_type in ['lane', 'roundabout'] and self.lane_id != '':
            car_leader = self.matched_static_path_veh[min(self.lane_idx, self.lane_num)][0]
            front_veh_real_x, car_leader_u = self.get_block_info(car_leader)

        else:
            if self.risk_veh_id:
                try:
                    risk_veh=self.get_veh_info_from_traffic(self.risk_veh_id)
                    print('risk_veh_id:',self.risk_veh_id)
                    veh_x=risk_veh['x']
                    veh_y=risk_veh['y']
                    veh_phi=risk_veh['phi']
                    veh_u=risk_veh['u']
                    x_,y_=world_to_self_car(veh_x,veh_y,self.x,self.y,self.phi)[:2]
                    front_veh_real_x = x_ if x_>0 else 100
                    car_leader_u = veh_u*math.cos(veh_phi)
                    self.vcl_real_dis=front_veh_real_x-0.5*(self.Length+risk_veh['Length'])
                except:
                    self.vcl_real_dis = front_veh_real_x = 100
                    car_leader_u = 30

            else:
                self.vcl_real_dis=front_veh_real_x=100
                car_leader_u=30


        ped_block=self.get_block_ped()
        self.TTC = self.vcl_real_dis / (max(self.u*math.cos(self.phi) - car_leader_u, 0.001))
        self.THW = self.vcl_real_dis / (self.u*math.cos(self.phi) + 0.001)
        print("THW:", self.THW)
        self.THW = np.clip(self.THW, 0, 100)

        alpha = np.clip(math.exp(1 - self.THW / 2), 0, 1)
        if self.vcl_real_dis > 30: alpha = 0
        target_v = alpha * max(self.vcl_real_dis / 10 - 1, 0) * car_leader_u + (1 - alpha) * self.v_A

        if self.THW < 2.5 - self.driver_nou: self.is_danger = True
        if self.THW > 3.5 - self.driver_nou: self.is_danger = False
        print(f"是否危险：{self.is_danger},前车距离:{self.vcl_real_dis},"
              f"前车速度:{car_leader_u}")
        if self.is_danger or self.vcl_real_dis < 3.0:
            self.ref_u = 0

        if self.J_value_junc and self.position_type == "junction":
            if self.J_value_junc[self.selected_path_id][0]:
                self.ref_u = 0
                print(f"是否碰撞：{self.J_value_junc[self.selected_path_id][0]},")

        target_v = np.clip(target_v, 0, max(car_leader_u, self.ref_u))
        print("期望速度:", target_v)
        print('危险，易发生碰撞') if self.safe_dis<=0.1 else print('安全')

        #========================new controller============================

        vx, vy = self.u, self.v
        w = abs(self.phi - self.phi_last)
        print('phi:', self.phi, 'last_phi:', self.phi_last, 'w:', w)
        self.phi_last = self.phi
        # ========================find leader===============
        # car_leader,y_,brake = self.select_leader()        #y_表示相邻车道前车占用当前车道，应该所在的位置。

        #4个障碍物，可以是静止，也可以是动态的
        # x, y, phi, u, v, omega

        obstacles = self.select_csf_obstacles()

        self.controller.obstacle = None
        self.controller.obstacle2 = None
        self.controller.obstacle3 = None
        self.controller.obstacle4 = None


        obstacle = Obstacle(obstacles[0])
        self.controller.set_obstacle(obstacle)
        obstacle2 = Obstacle(obstacles[1])
        self.controller.set_obstacle(obstacle2)
        obstacle3 = Obstacle(obstacles[2])
        self.controller.set_obstacle(obstacle3)
        obstacle4 = Obstacle(obstacles[3])
        self.controller.set_obstacle(obstacle4)
        # ====================================================

        # leader=[veh for veh in obstacles ]
        # leader = [veh for veh in self.nearest_vehs[:4] if veh['lane_id']==self.lane_id  ]


        # update ego vehicle's current states
        self.controller.update_values(self.x, self.y, self.phi, 0, w, vx if vx!=0 else 0.001, vy)

        ly = 0.2 * self.u + 5
        spn = int(ly / 0.5)

        # spn=1 #10
        print(f'选择静态路径第{spn+1}个点')

        if len(static_paths[0])>spn:
            ref_point=[static_paths[0][spn],static_paths[1][spn],static_paths[2][spn]]
            self.ref_x = ref_point[0]
            self.ref_y = ref_point[1]
            self.ref_phi = ref_point[2]
            self.ref_u = static_paths[3][-1]

            ref_point_=world_to_self_car(ref_point[0],ref_point[1],self.x, self.y,self.phi)

            ref_point_[2] = (self.lane_rad - self.phi + math.pi) % (2 * math.pi) - math.pi
            ref_point_ = np.append(ref_point_, target_v)

            print('ref_old:',ref_point,'ref_new:',ref_point_)

            # self.controller.update_reference_point(ref_point_[0],ref_point_[1],self.lane_rad ,static_paths[3][-1])
            self.controller.update_reference_point(ref_point_[0], ref_point_[1], ref_point_[2], target_v)
            # update desired speed for ego vehicle
            self.controller.update_desired_speed(target_v)
            self.controller.get_control_law("ccbf")

            accel=self.controller.throttle  # acceleration
            steer_=self.controller.steer  # steering angle

            if self.ref_u-self.u>0 and front_veh_real_x>30 :
                accel=2.0
            # ======================new controller end==============================
            # steer = steer * 0.2
            control_bound: tuple = ((-0.4, -7.0), (0.4, min(self.max_acc,2.0)))# lower bound -0.4（右转向22度）,-7 为车辆的一般减速度    # upper bound 0.4（左转向22度）， 2.5
            accel = np.clip(accel, control_bound[0][1], control_bound[1][1])
            self.accel_raw=accel_=copy.deepcopy(accel)

            #****************************************
            #对控制量方向盘转角进行限制，速度越大，转角范围越小
            self.steer_raw = steer_

            if self.position_type in ['lane', 'roundabout'] and self.lane_id != '':
                steer = self.steer_bound(steer_, ref_point_, front_veh_real_x, new_phi, control_bound)
                # accel = acc
                accel = self.acc_bound(accel_, front_veh_real_x, car_leader_u, ped_block, new_phi)

                if self.i_beha != 10: accel = np.clip(accel, -(4.0 + self.driver_nou * 4), 1.5 + 0.5 * self.driver_nou)
            else:
                # steer = np.clip(steer, -0.15, 0.15)
                steer = self.steer_bound(steer_, ref_point_, front_veh_real_x, new_phi, control_bound)

                accel = np.clip(accel_, -(4.0 + self.driver_nou * 4), 1. + 0.5 * self.driver_nou)
            self.pre_steer = steer = float(steer)
            self.pre_acc = accel = float(accel)

        else:


            accel = min(self.pre_acc,0.0)  # acceleration
            steer = min(self.pre_steer,0.0)  # steering angle


        if accel<0:
            print('【制动】', accel)
        else:
            print('【加速】',  accel)
        # accel=np.clip(accel,-7.0,2.0)
        # accel_=accel
        try:
            print('ccbf_accel:',accel_,'rule_acc:',accel,'TTC:',self.TTC,'THW:',self.THW,'前车真实距离front_veh_real_x:',front_veh_real_x,'前车速度：',car_leader_u)

        except:...

        assert isinstance(steer,float),f'steer:{steer}'
        assert isinstance(accel, float), f'accel:{accel}'

        print('(CCBF) car following control, acc: {:.2f}, steer: {:.2f},自车朝向:{:.4f}，道路朝向：{:.4f}，自车速度:{:.2f}'.format(accel,steer,self.phi,self.lane_rad,self.u))
        self.controller.acc_lon_pre=accel
        return [accel, steer]



    def select_csf_obstacles(self):
        selected_obstacle=[]
        def select_leaders():
            for i in self.matched_static_path_veh.keys():
                if abs(i - self.lane_idx)>1:continue
                veh=self.matched_static_path_veh[i][0]
                if i==self.selected_path_id:
                    vehf=self.matched_static_path_veh[i][1]
                else:vehf={}
                if not veh and not vehf:continue
                if veh:
                    selected_obstacle.append(veh)
                if vehf:
                    selected_obstacle.append(vehf)

        selected_obstacle=self.nearest_vehs[:4]
        if self.test:select_leaders()
        print(f"selected_vehicles:{selected_obstacle}")
        obstacles = []
        empty_car = [999., 999., 0., 0.0, 0.0, 0.0]
        if len(selected_obstacle) >= 4:
            for i in range(4):
                # obs_state = [selected_obstacle[i]['x'], selected_obstacle[i]['y'], selected_obstacle[i]['phi'],
                #              selected_obstacle[i]['u'] * math.sin(selected_obstacle[i]['phi']) - self.u,
                #              selected_obstacle[i]['u'] * math.cos(selected_obstacle[i]['phi']), 0.0]
                obs_state = [selected_obstacle[i]['x'], selected_obstacle[i]['y'], selected_obstacle[i]['phi'],
                             selected_obstacle[i]['u'] * math.cos(selected_obstacle[i]['phi']) ,
                             selected_obstacle[i]['u'] * math.sin(selected_obstacle[i]['phi']), 0.0]
                obstacles.append(obs_state)
        else:
            num_empty = 4 - len(selected_obstacle)
            for i in range(len(selected_obstacle)):
                obs_state = [selected_obstacle[i]['x'], selected_obstacle[i]['y'], selected_obstacle[i]['phi'],
                             selected_obstacle[i]['u'] * math.cos(selected_obstacle[i]['phi']) ,
                             selected_obstacle[i]['u'] * math.sin(selected_obstacle[i]['phi']), 0.0]
                obs_state_=copy.deepcopy(obs_state)
                obs_state_[0],obs_state_[1],obs_state_[2] = world_to_self_car(obs_state[0],obs_state[1] ,self.x, self.y, self.phi)
                print('转换后障碍物:',i,obs_state_)
                obstacles.append(obs_state)

            for i in range(num_empty):
                obstacles.append(empty_car)


        print("obstacle information")
        print("obstacles: ", obstacles)
        return obstacles

    def select_csf_obstacles_G(self):
        selected_obstacle = []

        def select_leader():
            # self.old_lane_id

            veh = self.matched_static_path_veh[self.lane_idx][0]
            if veh:
                selected_obstacle.append(veh)

        select_leader()

        obstacles = []
        empty_car = [999., 999., 0., 0.0, 0.0, 0.0]

        if len(selected_obstacle) >= 1:
            obs_state = [selected_obstacle[0]['x'], selected_obstacle[0]['y'], selected_obstacle[0]['phi'],
                         selected_obstacle[0]['u'] * math.cos(selected_obstacle[0]['phi']),
                         selected_obstacle[0]['u'] * math.sin(selected_obstacle[0]['phi']), 0.0]
            obstacles.append(obs_state)
        else:
            obstacles.append(empty_car)

        return obstacles

    def LC_condition(self,front_veh_real_x,car_leader_u,thw_range):
        if front_veh_real_x < 100: #todo test 0805
            self.TTC = front_veh_real_x / (max(self.u*math.cos(self.phi) - car_leader_u, 0.001))
            self.THW = front_veh_real_x / (self.u*math.cos(self.phi) + 0.001)
            self.TTC=np.clip(self.TTC,0.0,100.0)
            self.THW=np.clip(self.THW,0.0,100.0)
        else:
            self.TTC = 100.0
            self.THW = 100.0
        if self.safe_dis > 0.1:
            if front_veh_real_x > 10 or self.THW > 2:
                dis_condition = True
            elif self.vcl_lat_dis > 0.3 and self.THW > 1:
                dis_condition = True
            else:
                dis_condition = (self.vcl_lat_dis > 0.3 and front_veh_real_x > np.clip(self.u, 1, 10))
        else:
            dis_condition = False
        neb_veh = self.matched_static_path_veh[self.selected_path_id][0]
        neb_leader_x, neb_leader_v = self.get_block_info(neb_veh)
        if neb_leader_x > 10 : #todo test 0806
            if front_veh_real_x-3 > 0:
                lc_condition=True
            else:
                if self.vcl_lat_dis>0:lc_condition=True
                else:lc_condition=False
        else:lc_condition=False
        print('neb_leader_x:',neb_leader_x)

        # lc_condition = neb_leader_x > 10 and self.vcl_lat_dis * (front_veh_real_x-5) < 0
        thw_range = [2.5 - self.driver_nou, 3.5 - self.driver_nou] if self.position_type == 'lane' else [2, 3]
        dis_condition_f = (front_veh_real_x < 10 and self.vcl_lat_dis < 0.1) or 0 < self.THW < thw_range[
            0] or self.safe_dis < 0.1   # and self.safe_dis!=1
        return lc_condition,dis_condition,dis_condition_f
    def acc_bound(self, accel_, front_veh_real_x, car_leader_u, new_phi):
        # 对控制量加速度进行限制，当离前车真实距离或TTC达到阈值值，采用制动
        delta_v = np.clip(self.ref_u - self.u,-7.,2.)
        thw_range = [2.5 - self.driver_nou, 3.5 - self.driver_nou] if self.position_type == 'lane' else [2, 3]
        lc_condition, dis_condition, dis_condition_f = self.LC_condition(front_veh_real_x, car_leader_u,thw_range)

        # accel_=copy.deepcopy(accel)

        decelerate_value = max((self.pre_acc - 2) * (2 - self.safe_dis),
                               -2 * max((thw_range[0] - self.THW), 0.1) * (5 / min(front_veh_real_x, 5)) ** 2 * (
                                       2 - self.safe_dis) ** 2 * self.u
                               if self.THW < thw_range[0] else -1 * self.u, -7)
        print('decelerate_value:',decelerate_value,'safe_dis:',self.safe_dis,'delta_v:',delta_v,'vcl_lat_dis:',self.vcl_lat_dis)
        print('lc_condition:',lc_condition,'dis_condition:',dis_condition,'dis_condition_f:',dis_condition_f)
        low_v = 2
        if self.lane_idx != self.selected_path_id:  # 换道不碰撞不减速
            if low_v < self.u:
                if (self.THW > 0.5 * thw_range[0] ) and self.safe_dis != 0:
                    if thw_range[0] * 0.5 < self.THW < thw_range[1] :
                        if lc_condition and dis_condition:
                            accel = min(1.5, max(self.pre_acc, 0) + 0.4, delta_v)
                        else:
                            accel = max(min(self.pre_acc, 0) - 0.4, -0.5 * self.u)
                    # elif self.THW==-1:
                    #     accel=min(1., self.pre_acc + 1, delta_v)

                    else:
                        if lc_condition and dis_condition:
                            accel = min(1.5, max(self.pre_acc, 0) + 0.4, delta_v)
                        else:
                            accel = max(min(self.pre_acc, 0) - 0.4, -0.5 * self.u)

                else:
                    accel = decelerate_value
            else:
                # accel = np.clip(accel, 0., 1.)
                if lc_condition and dis_condition:
                    accel = min(2., max(self.pre_acc, 0) + 0.5, delta_v)
                else:
                    accel = decelerate_value

                # if lc_conditon and dis_condition:
                #     accel = np.clip(5 - self.u, 0., 2.)

            # if self.i_beha != 0:
            #     ego_info_u = self.ego_info[self.test_veh_id][1].u
            #     if front_veh_real_x > 10 and neb_leader_x > 10:
            #         accel = 1. if self.u < ego_info_u else 0.

        else:

            if low_v < self.u < self.ref_u:
                if (self.THW > thw_range[0] ) and self.safe_dis != 0:
                    if thw_range[0] < self.THW < thw_range[1]:
                        if dis_condition_f:
                            accel = decelerate_value
                        else:
                            # accel = min(0.,self.pre_acc)
                            accel=accel_

                    else:
                        if self.i_beha > 0 and abs(new_phi) < 0.05:
                            accel = min(2., self.pre_acc + 1, delta_v)
                        else:
                            if dis_condition_f:
                                accel = decelerate_value
                            else:
                                # accel = min(2., self.pre_acc + 1, delta_v)
                                accel=accel_

                else:
                    accel = decelerate_value
            elif self.u >= self.ref_u:
                if dis_condition_f or self.safe_dis < 1:
                    accel = decelerate_value
                else:
                    accel = delta_v

            else:
                # accel = np.clip(accel, 0., 1.)
                if dis_condition_f:
                    accel = decelerate_value
                else:
                    # accel = min(1., self.pre_acc + 1, delta_v)
                    accel=accel_

            if self.i_beha == 10: accel = np.clip(max(self.pre_acc - 2, - 2 * self.u),-7.,0.)
            alpha=0.1
            def low_pass_filter():
                return alpha*accel+(1-alpha)*self.pre_acc
            if self.is_danger and 1.8<self.THW<2.2:accel=low_pass_filter()
        print('acc_bound:',accel)
        if accel_>0:
            accel=accel if accel>0 else accel_
        else:
            accel=accel if accel<0 else accel_
        accel=np.clip(accel,-7.0,2.0)
        return accel


    def steer_bound(self, steer_, ref_point_, front_veh_real_x, new_phi, control_bound):
        delta_y = ref_point_[1]

        delta_phi = (self.ref_phi - self.phi+math.pi)%(2*math.pi)-math.pi
        p_index = 0.6 * delta_y / 3 +  0.45 * delta_phi / 0.4

        if p_index * steer_ > 0:
            ...
        else:
            steer_ = p_index * abs(steer_)

        steer_ = np.clip(steer_, -0.25, 0.25)

        def common_bound(steer_):
            if (abs(new_phi) < 0.1 and abs(ref_point_[1]) < 0.1):
                cof_steer = 0.02 + self.curve_degree * 0.06  # 不换道时控制steer幅度 #0.25
                if abs(self.pre_steer - steer_) > 0.1:
                    # steer_ = 0.5 * (self.pre_steer + steer_)
                    steer_ = np.sign(steer_) * min(abs(0.5 * (self.pre_steer + steer_)),
                                                   abs(self.pre_steer + 0.05 * np.sign(steer_)))

            else:  # 0.2
                print('【方向盘纠正】')
                # cof_steer = 0 if steer_ * (self.new_phi-rad_) > 0 else 0.5  #
                cof_steer = np.clip(0.4 * (abs(ref_point_[1]) + abs(new_phi)), 0, 1)
                if abs(steer_) < 0.1: steer_ = 0.2 / (abs(steer_) + 0.01) * steer_


                if abs(self.pre_steer - steer_) > 0.2:
                    # steer_ = 0.5 * (self.pre_steer + steer_)
                     steer_ = np.sign(steer_) * min(abs(0.5 * (self.pre_steer + steer_)),
                                                   abs(self.pre_steer + 0.1 * np.sign(steer_)))
            return steer_,cof_steer

        if self.position_type=='junction' or self.lane_id=='':
            print('在路口中')
            steer_,cof_steer = common_bound(steer_)
            if self.lane_rad>1.5:steer_,cof_steer=2*steer_,2*cof_steer
        else:
            if self.lane_idx != self.selected_path_id:
                cof_steer = 0.6 + 0.4 * min(3. / (front_veh_real_x + 0.01),
                                            1)  # if steer_*(self.lane_idx-self.selected_path_id)>0  else 0.1#0.5

                if abs(self.pre_steer - steer_) > 0.3:
                    steer_ = np.sign(steer_) * min(abs(0.5 * (self.pre_steer + steer_)),
                                                   abs(self.pre_steer + 0.3 * np.sign(steer_)))
                if abs(new_phi) > 0.3:
                    steer_ = -new_phi / 2
            else:
                steer_,cof_steer = common_bound(steer_)

        if self.u > 8: cof_steer = 0.5 *8/self.u* cof_steer
        if self.u<3:
            cof_steer=np.clip(3*cof_steer,0,0.4)
            steer_=1.5*steer_ #todo
        print('cof_steer:', cof_steer)
        steer = np.clip(steer_, cof_steer * control_bound[0][0], cof_steer * control_bound[1][0])
        alpha=0.6
        def low_pass_filter():
            if abs(steer)>0.02:
                return alpha * steer + (1 - alpha) * self.pre_steer
            else: return 0

        # if abs(steer)<0.05:steer=low_pass_filter()
        # if abs(steer) < 0.02:
        #     return 0
        return steer


    def safe_evaluation(self, idx, vehs_relation):
        if vehs_relation:
            risk = self.eval_podar( idx, vehs_relation)
            safe_value = (2.3 - risk) / 2.3
        else:safe_value = 1
        return safe_value
    def get_xy_translane(self):
        lane_idx=self.lane_idx
        tag=False
        if lane_idx not in [1,self.lane_num] :
            if len(self.static_path.reference_lines) > 2 :
                pass
            else:
                tag=True
        elif lane_idx==self.lane_num==1:
            pass
        else:
            if len(self.static_path.reference_lines) > 1:
                pass
            else:
                tag = True


        for i in range(1,self.lane_num+1):
            if lane_idx in [1,self.lane_num] and abs(lane_idx-i)>1:
                continue
            if not tag: #todo直接用静态路径计算有问题

                def get_new_point():
                    x=self.x-(lane_idx-i)*self.d*math.sin(self.lane_rad)
                    y=self.y+(lane_idx-i)*self.d*math.cos(self.lane_rad) #self.phi
                    return {'x':x , 'y':y }
                point=get_new_point()
                self.xy_lane[i]=point

            else:   #patch for static paths num bug
                try:

                    lane_id = self.static_path.reference_lines[i - 1 if lane_idx != self.lane_num and self.lane_num>2 else i - 2].lane_ids[0]
                    path_id=[k for k,v in self.lane_dict.items() if v==lane_id][0]
                    point = self.static_path.reference_lines[i-1 if lane_idx!=self.lane_num and self.lane_num>2 else i-2].points[0]
                    x=point.x
                    y=point.y

                except:
                    path_id=[i_  for i_ in range(1,self.lane_num+1) if i_ !=lane_idx and self.lane_num>2 and abs(i_-lane_idx)<2][-1]
                    x_=list(self.xy_lane.values())[0]['x']
                    y_ = list(self.xy_lane.values())[0]['y']
                    point={'x': x_, 'y': y_-self.d*math.cos(self.lane_rad)} if path_id>list(self.xy_lane.keys())[-1] else {'x': x_, 'y': y_+self.d*math.cos(self.phi)}
                    x=point['x']
                    y=point['y']
                self.xy_lane[path_id] = {'x': x, 'y': y}



    def eval_podar(self, idx, ov_concern):
        l, w,ms1,md,x,y,u,phi,acc_lon= self.Length,self.Width,self.Weight,self.max_dec,self.x,self.y,self.u,self.phi,self.acc_lon
        podar = PODAR()
        surr_list = []
        for _ in ov_concern:
            if not _:
                continue
            surr_list.append(_['id'])
        podar.ego_surr_list = {self.id: surr_list}
        # [step 1] set static parameters (only once)
        podar.add_ego(name=self.id, length=l, width=w, mass=ms1, max_dece=md)
        # [step 2] set dynamic information
        xy=self.xy_lane[idx]
        # print(f'xy:{xy},idx:{idx}')         #todo　平移时
        podar.update_ego(name=self.id, x0=xy['x'], y0=xy['y'], speed=u, phi0=phi, a0=acc_lon,length=(u / 22) * 10+l if idx!=self.lane_idx and self.i_beha==0 else l)
        risk = self.cul_risk( podar, ov_concern)
        podar.reset()
        return risk

    def cul_risk(self, podar, ov_concern):
        for _ in ov_concern:
            if not _:
                continue
            podar.add_obj(name=_['id'], x0=_['x'], y0=_['y'], speed=_['u'],phi0=_['phi'])  #a0=_['lon_acc'], length=_['Length'], width=_['Width']
        risk, if_real_collision, if_predicted_collision = podar.estimate_risk(self.id)
        risk = min(risk , 2.3)
        risk = risk if risk > 0.2 else 0
        return risk

    def traffic_evaluation(self, vehs_relation:list):
        v_d = self.target_v
        car_leader = vehs_relation[0]

        if car_leader:
            real_dis,v_l=self.get_block_info(car_leader)
            d_b = 30.    # max(0.0001, 3.6 * v_l)
            T=3.6
            def traffic_eval_method2():
                if real_dis>3:
                    if real_dis>d_b:return v_d
                    else:
                        #version 1.0
                        # return min(0.5*real_dis/d_b*v_d+ 0.5*v_l, v_d)
                        #version 2.0
                        # return  (real_dis / d_b+0.1*(min(v_l/self.u,1)-1)) * v_d
                        #version 3.0
                        # return min(real_dis / d_b + 0.1 * (v_l / np.clip(self.u,1,v_d) - 1),1) * v_d
                        return min((real_dis - 3) / T, v_d, v_l)
                else:return 0
            v_d0=traffic_eval_method2()
            traffic_value = round(v_d0 / v_d, 2)
        else:traffic_value=1
        return traffic_value
    def economy_evaluation(self,idx, vehs_relation):
        ...
        #m*a*v*t #记录每条路径的加速度、速度

        car_leader = vehs_relation[0]
        if car_leader:

            acc=self.cul_IDM_ctrl(car_leader)
            economy_value=np.clip(1-acc*self.u*0.1/3,0,1)
        else:
            economy_value=1
        # print(f'idx:{idx},economy_value:{economy_value}')
        return economy_value

    def comfort_evaluation(self,idx, vehs_relation):
        ...
        #|a|,rms,每条路径记录1s内的加速度均方差
        car_leader = vehs_relation[0]
        if car_leader:
            # real_dis,v_l=self.get_block_info(car_leader)
            acc = self.cul_IDM_ctrl(car_leader)
            acc=np.clip(acc,-7.0,2.0)
            jerk=abs(acc-self.pre_acc)
            w=self.phi-self.phi_last

            var=abs(acc)+jerk+abs(w)

            print(f"idx:{idx},加速度变化和为:{var},acc:{acc},jerk:{jerk},w:{w}")
            var_max=20
            comfort_value=np.clip(1-var/var_max,0,1)


        else:comfort_value=1
        print('comfort_value：',comfort_value)
        return comfort_value


    def maintain_last_10_frames(self,frames_list, new_frame):
        # 如果列表长度不足10，复制最早的帧直到满足10帧
        while len(frames_list) < 10:
            frames_list.append(frames_list[0])
        # 如果列表长度达到10，移除最旧的帧
        if len(frames_list) >= 10:
            frames_list.pop(0)
        # 添加新帧
        frames_list.append(new_frame)
        return frames_list

@dataclass
class Cosim():
    token = 'eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJ1aWQiOjEzLCJvaWQiOjEwMSwibmFtZSI6IueGiuadsCIsImlkZW50aXR5Ijoibm9ybWFsIiwicGVybWlzc2lvbnMiOltdLCJpc3MiOiJ1c2VyIiwic3ViIjoiTGFzVlNpbSIsImV4cCI6MTc0NzQ4NDkyOCwibmJmIjoxNzQ2ODgwMTI4LCJpYXQiOjE3NDY4ODAxMjgsImp0aSI6IjEzIn0.AIPtBRsBGfocc-AbtIhyRZ3yiVscCWxRcpJ4D3_aFsg'
    metadata = [('authorization','Bearer ' + token)]
    # http = 'qianxing-grpc.risenlighten.com:80'
    http = 'qianxing-grpc.risenlighten.com:443'
    # 证书文件处理：如果不存在则使用默认凭证
    try:
        cert_file = 'qianxing-grpc.risenlighten.com_public.crt'
        if os.path.exists(cert_file):
            credentials = grpc.ssl_channel_credentials(
                root_certificates=open(cert_file, 'rb').read())
        else:
            # 证书不存在时使用默认凭证
            credentials = grpc.ssl_channel_credentials()
            print(f"警告: 证书文件 {cert_file} 不存在，使用默认凭证")
    except Exception as e:
        credentials = grpc.ssl_channel_credentials()
        print(f"警告: 读取证书失败，使用默认凭证 - {e}")
    # http='127.0.0.1:8290'  #桌面端lasvsim连接grpc用
    Max_Msg_Size = 1024 * 1024 * 1024  # 20M
    # 创建channelArguments对象来设置选项
    channel_args = [('grpc.max_send_message_length',Max_Msg_Size),
                    ('grpc.max_receive_message_length', Max_Msg_Size),
                    ('grpc.default_timeout', 100)]
    #=============================================异常行为设置============================================================
    happended_beha_list,ctrl_vehs=[],[]
    beha_group = {'A': [1,2,3, 4, 5, 6, 7,8, 9,10], 'B': [2, 3, 4, 5, 6, 7,8, 9,10], 'C': [3,4, 5, 6, 7,8, 9,10]}
    #1:'加塞',2:'向右超车',3:'连续换道',4:'压线行驶',5:'骑线行驶',
   # 6:'变速行驶',7:'慢车道高速行驶',8:'快车道慢速行驶',9:'快车道停车',10:'急刹车',
   # 11:'车道内倒车',12:'蛇形驾驶',13:'龟速驾驶',14:'不按导向行驶',
    P_dict = {1: 0.1, 2: 0.1, 3: 0.2, 4: 0.3, 5: 0.4, 6: 0.5, 7: 0.6, 8: 0.7, 9: 0.8, 10: 0.2, 11: 0.0,12: 0.0,13:0.0,14:0.3}
    P_dict = {1: 0.0, 2: 0.0, 3: 0., 4: 0.9, 5: 0.0, 6: 0.0, 7: 0.0, 8: 0.0, 9: 0.0, 10: 0.0, 11: 0.0, 12: 0.0,13:0.0,14:0.0}

    abnormal_work=True
    all_beha_happen=False
    # ==================================================================================================================
    step_num=500
    ctrl_vnum=1   #多车控制，车辆数量，包括ego车
    pop_num=0
    sel_idx=0
    ab_veh='环境车辆2'
    task_id,record_id,vehicle_id = 11962,34089,'ego'
    random.seed(99)
    vehicle_id_list = [vehicle_id]
    ego_position_type='lane'
    ctrl_rules=['环境','测试','ego']
    ctrl_npc=True
    save_veh_data=False #保存车辆信息
    run_qifa=True #启发式方法生成异常行为
    lane_info_d={}
    abnormal_veh_dict={}
    progress_times,save_time,data_num,i_beha = 0,0,0,0
    choosed_list,vehicle_id_list_new,veh_id_around,control_value,used_names_list,abnormal_veh_list = [],[],[],[],[],[],
    x_list, y_list, u_list, phi_list, acc_list, idx_list = [], [], [], [], [], []
    allpeds_info,all_vehs_pos,allvehs_info,=[],[],[]
    key_veh= {}
    veh_info,agent,ctrl_value,ego_info,abnormal_veh_status,case_info,jam_vehs_l = {},{},{},{},{},{'test_veh_id':vehicle_id},{}
    old_file_path, simulation_id,leader_id = '','',''
    controller = PID.PIDPathFollower(dt=0.1)


    def run(self, test_dict=None):
        num=self.step_num
        if test_dict is None:
            test_dict = {}
        with grpc.secure_channel(self.http,self.credentials, options=self.channel_args) as channel:
            stub = simulation_pb2_grpc.SimulationStub(channel)
            self.simulation_start(stub)
            file_path =self.file_path= self.built_file_dir(file_type='pkl')
            abnormal_veh_dict={}
            stub_map = scenario_pb2_grpc.ScenarioStub(channel)


            def get_veh_dict(veh_id)->dict:
                veh_base = stub.GetVehicleBaseInfo(
                    simulation_pb2.GetVehicleBaseInfoReq(simulation_id=self.simulation_id, id_list=[veh_id]),
                    metadata=self.metadata)
                veh_base=veh_base.info_dict
                veh_pos = stub.GetVehiclePosition(
                    simulation_pb2.GetVehiclePositionReq(simulation_id=self.simulation_id, id_list=[veh_id]),
                    metadata=self.metadata)
                veh_pos= veh_pos.position_dict
                # print("veh_pos_dis_to_link_end",list(veh_pos.values())[0].dis_to_link_end)

                return dict(Length=list(veh_base.values())[0].base_info.length,
                                Width=list(veh_base.values())[0].base_info.width,
                                Weight=list(veh_base.values())[0].base_info.weight,
                                # max_dec=veh_base.max_dec,
                                # max_acc=veh_base.max_acc,
                                link_id=list(veh_pos.values())[0].link_id,
                                veh_id=veh_id)
            step_whole_time_l=[]
            step_model_time_l=[]
            step_csf_time_l=[]
            for i in range(num):
                start_time = time.time()


                print("=" * 100,'\n',f'i:{i}')
                result = self.step(stub)
                if result: break
                #==============车辆全量信息====================================
                all_vehs_pos = self.get_allvehs_position(stub)  # 存为Pickle

                self.allvehs_info = all_vehs_pos
                #===========行人==============



                if i > 0:

                    if not self.vehicle_id_list_new and i>0:  # todo 找最近10辆控制车

                        ctrl_vehs = []
                        # ctrl_vnum=0
                        ctrl_list = self.get_ctrl_vehs(all_vehs_pos)
                        self.vehicle_id_list_new =  ctrl_list
                        for veh_id in self.vehicle_id_list_new:
                            veh_info=get_veh_dict(veh_id)
                            ctrl_vehs.append(Surr(veh_id, veh_info,test_dict))
                            # ctrl_vehs.append(veh_info)
                    if self.abnormal_work and not self.abnormal_veh_dict:
                        abnormal_veh_dict=self.ctrl_abnormal_veh(all_vehs_pos)
                        try:
                            veh_id=list(abnormal_veh_dict.keys())[0]
                            if veh_id not in [veh.id for veh in ctrl_vehs]:
                                veh_info = get_veh_dict(veh_id)
                                ctrl_vehs.append(Surr(veh_id, veh_info, test_dict))
                                # ctrl_vehs.append(veh_info)
                                print('添加车辆id:', veh_id)
                                self.vehicle_id_list_new.append(veh_id)
                        except:...
                    if self.abnormal_work and self.run_qifa :
                        if self.ab_veh not in [veh.id for veh in ctrl_vehs]:
                            veh_info = get_veh_dict(self.ab_veh)
                            ctrl_vehs.append(Surr(self.ab_veh, veh_info, test_dict))
                            # ctrl_vehs.append(veh_info)
                            print('添加车辆id:', self.ab_veh)
                            if self.ab_veh not in self.vehicle_id_list_new:
                                self.vehicle_id_list_new.append(self.ab_veh)
                    if i % 50 == 0 and self.all_beha_happen:
                        unhappened_beha_list = [key for key, item in self.P_dict.items() if
                                                key not in self.happended_beha_list]
                        for beha_i in unhappened_beha_list:
                            self.P_dict[beha_i] = min(self.P_dict[beha_i] * 2, 1)



                    if i % 30 == 0:
                        ctrl_list = self.get_ctrl_vehs(all_vehs_pos)
                        # pop_cars = [item for item in self.vehicle_id_list_new if item not in ctrl_list]
                        for item in ctrl_vehs:
                            if isinstance(item,dict):veh_id=item.get('veh_id')
                            else:veh_id=item.id
                            abnormal_vehs=[k for k,v in self.abnormal_veh_dict.items()]
                            if item.id not in ctrl_list and item.id not in abnormal_vehs:    #dict:item.get('veh_id')|item.id
                                print('车辆id:',item.id)
                                print('ctrl_list:', ctrl_list)
                                index = next(
                                    (index for index, d in enumerate(ctrl_vehs) if d.id == item.id), None)
                                ctrl_vehs.pop(index)
                                self.pop_num += 1
                                print("移除车辆总数", self.pop_num, '车辆id:', veh_id)
                        ctrl_veh_idlist=[item.id if isinstance(item,object) else item.get('veh_id') for item in ctrl_vehs]
                        for veh_id in ctrl_list:
                            if veh_id in ctrl_veh_idlist:
                                continue
                            else:
                                veh_info = get_veh_dict(veh_id)
                                ctrl_vehs.append(Surr(veh_id, veh_info, test_dict))
                                # ctrl_vehs.append(veh_info)
                                print('添加车辆id:', veh_id)

                        self.vehicle_id_list_new =  ctrl_list
                    print(f'控制车辆列表：{self.vehicle_id_list_new}')
                    if i==num-1:
                        with open(os.path.join(file_path, 'ctrl_vehs.pkl'), 'wb') as file:
                            pickle.dump({'ctrl_vehs': self.vehicle_id_list_new}, file)
                    if self.vehicle_id_list_new:
                        step_model_time=[]
                        csf_time=[]
                        if True:
                            for num_,veh in enumerate(ctrl_vehs):
                                print(f'控制第{num_ + 1}辆车,id为{veh.id},总共{len(ctrl_vehs)}辆车')
                                # if num_==0:self.make_jam_car(stub, all_vehs_pos)  # todo 固定车辆，发生前方停车事件
                                vehicle=self.get_veh_info(stub,veh.id)
                                pos_Info=list(vehicle[0].values())[0]
                                move_Info=list(vehicle[1].values())[0]
                                veh_Info=(pos_Info,move_Info)
                                veh_segment_id = pos_Info.segment_id
                                veh_link_id = pos_Info.link_id
                                veh_lane_id = pos_Info.lane_id
                                veh_dis_to_link = pos_Info.dis_to_lane_end

                                print("veh_dis_to_link",veh_dis_to_link)

                                static_paths = stub.GetVehicleReferenceLines(simulation_pb2.GetVehicleReferenceLinesReq(simulation_id=self.simulation_id,vehicle_id=veh.id), metadata=self.metadata)

                                # map_info=self.getMapinfo(stub_map)
                                if veh.junction_id:
                                    movement=self.getMovelist(stub,junction_id=veh.junction_id)


                                veh_nav = self.getNavinfo(stub, veh.id)
                                veh_nav_list=veh_nav.navigation_info.link_nav

                                if not veh_link_id or not veh_lane_id:print('link:',veh_link_id,'lane:',veh_lane_id)
                                if len(static_paths.reference_lines)<1 or (not veh_link_id and False) or veh.c_time>20:

                                    print('-+' * 10 + '被移除车辆：', veh.id, '静态路径数量:', len(static_paths.reference_lines),
                                          'link:', veh_link_id, '-+' * 10)
                                    ctrl_vehs.pop(num_)
                                    if veh.id in self.vehicle_id_list_new:
                                        self.vehicle_id_list_new.remove(veh.id)
                                    self.pop_num += 1
                                    print("移除车辆总数", self.pop_num)
                                    continue
                                # if veh.id==self.ab_veh and veh.i_beha==0:
                                #     ctrl_vehs.pop(num_)


                                if self.abnormal_work:self.abnormal_beha_info(veh,abnormal_veh_dict)    #异常行为处理
                                else:self.case_info = {'test_veh_id': self.vehicle_id}
                                time_model_begin = time.time()
                                ############################################
                                if veh.id==self.vehicle_id:
                                    ...
                                    # ego_info=list(filter(lambda d: list(d.keys())[0] == self.vehicle_id, all_vehs_pos))[0]
                                    # # if ego_info[veh.id][1].u>14:
                                    # #     self.control_veh(stub, veh.id,[-1.0,0.0])
                                    # try:
                                    #     self.save_ego_info(ego_info)
                                    # except:...
                                    # continue
                                if veh.id==self.ab_veh: #veh.i_beha!=0  ，veh.id==self.ab_veh
                                    veh_info=list(filter(lambda d: list(d.keys())[0] == veh.id, all_vehs_pos))[0]
                                    try:
                                        self.save_veh_info(veh_info,veh.id)
                                    except:...



                                veh_values = veh.update(self.allpeds_info,veh_Info,all_vehs_pos,static_paths,veh_nav_list,i_beha=self.i_beha,case_info=self.case_info ) #if veh.id=='ego' else [[0.5],[0]]
                                time_model_end = time.time()
                                model_time=time_model_end-time_model_begin
                                csf_time.append(veh.csf_time)
                                print('机动车模型控制单辆车计算耗时{:<1.4f}s'.format(model_time))
                                step_model_time.append(model_time)
                                if veh.id == self.vehicle_id and veh.position_type=='junction':
                                    self.ego_position_type='junction'
                                # if veh.id == 'ego':veh_values['control_value']=[-7,0]
                                # if veh.dis_to_link_end<20:veh_values['control_value']=[-7,0]
                                # if veh.id in ['环境车辆8']:veh_values['control_value']=[-7,0]
                                if self.run_qifa and veh.id==self.ab_veh : #veh.i_beha!=0 ,veh.id==self.ab_veh

                                    ctrl_value = self.qifa_ctrl(i,veh,static_paths, veh.i_beha)
                                    self.control_veh(stub, veh.id, ctrl_value)
                                else:
                                    self.control_veh(stub, veh.id, veh_values['control_value'])
                                ############################################
                                self.save_veh_values(file_path,veh_values,veh,abnormal_veh_dict,i)

                            step_model_time_l.append(step_model_time)
                            step_csf_time_l.append(csf_time)
                            # step_model_time.clear()
                end_time = time.time()
                step_whole_time=end_time-start_time
                step_whole_time_l.append(step_whole_time)

                print(f'单步耗时{round(step_whole_time,2)}s')
                # document_name = './projects/data/thesis/time'
                # with open(os.path.join(document_name,'wd_time.csv'),'w',newline='') as f:
                #     writer=csv.writer(f)
                #     writer.writerow(['step','model_time','csf_time','whole_time'])
                #     i=0
                #     for mt,ct,wt in zip(step_model_time_l,step_csf_time_l,step_whole_time_l):
                #         i+=1
                #         writer.writerow([i,np.mean(mt),np.mean(ct),wt])

            # self.save_ego_info_tocsv()
            self.save_traj_info_tocsv()
            self.simulation_stop(stub)



    def qifa_ctrl(self,i,veh,static_paths,beha:int):
        t_dol = [80,90,130]
        t_sub = [60,66,130]
        t_oor = [20, 120, 130]
        turn_l=[-1,0,1]#1左转，0直行，-1右转
        acc_l=[-1,0,1,2]#1加速，0原速，-1减速,-2急减速，
        ctrl_value_dol=[[1,0],[0,-1],[0,0.5]]
        ctrl_value_sub = [[1, 0], [0, 1], [-2, 0]]
        ctrl_value_oor = [[1, -1], [1, 0], [-1, 1]]
        car_dol='npc35'
        car_sub = 'npc35'
        car_oor = '环境车辆1'
        def pid_ctrl(static_path,target_v,y_bias=0):
            points=static_path.points
            points_l=self.interpolate_points((points[0].x,points[0].y),(points[1].x,points[1].y))
            spn = 10
            ref_point = [points_l[spn][0], points_l[spn][1]]
            self.controller.update_values(0, 0, 0, veh.u, veh.v, 0)
            ref_point_ = world_to_self_car(ref_point[0], ref_point[1], veh.x, veh.y, veh.phi)
            ref_point_[1] = ref_point_[1] + y_bias
            ref_point_[2] = (veh.lane_rad - veh.phi + math.pi) % (2 * math.pi) - math.pi
            ref_point_ = np.append(ref_point_, target_v)
            print('ref_old:', ref_point, 'ref_new:', ref_point_)
            ctrl_value=self.controller.follow_path(ref_point_)
            ctrl_value=np.array(ctrl_value)
            ctrl_value[0]=np.clip(ctrl_value[0],-7.0,2.0)
            if abs(ref_point_[1])>1:
                ctrl_value[1]=np.clip(ctrl_value[1],-0.1,0.1)
            else:ctrl_value[1]=np.clip(ctrl_value[1],-0.01,0.01)
            print('ctrl_value:',ctrl_value)
            return ctrl_value

        def get_target_v(ctrl_value_raw,n:int):
            if ctrl_value_raw[n][0] >= 0:
                target_v = 8 + ctrl_value_raw[n][0] * 7
            else:
                target_v = 16 + 8 * ctrl_value_raw[n][0]
            return target_v

        def get_sel_idx(ctrl_value_raw):
            if ctrl_value_raw[1] in [0,0.5]:
                sel_idx = veh.lane_idx
            else:
                if self.sel_idx == 0:
                    sel_idx = self.sel_idx = veh.lane_idx - ctrl_value_raw[1]
                else:
                    if self.sel_idx == veh.lane_idx:
                        self.sel_idx = 0
                        sel_idx = veh.lane_idx
                    else:sel_idx = self.sel_idx
            return sel_idx

        def get_ctrl_value(t_raw,ctrl_value_raw,static_paths):

            if i <=t_raw[0]:
                target_v=get_target_v(ctrl_value_raw,0)
                sel_idx=get_sel_idx(ctrl_value_raw[0])
                static_path=static_paths.reference_lines[sel_idx-1]
                ctrl_value=pid_ctrl(static_path,target_v)
            elif t_raw[0]<i<t_raw[1]:
                target_v=get_target_v(ctrl_value_raw,1)
                sel_idx=get_sel_idx(ctrl_value_raw[1])
                static_path = static_paths.reference_lines[sel_idx - 1]
                ctrl_value=pid_ctrl(static_path,target_v)

            elif t_raw[1]<i<t_raw[2]:
                target_v = get_target_v(ctrl_value_raw,2)
                sel_idx=get_sel_idx(ctrl_value_raw[2])
                static_path = static_paths.reference_lines[sel_idx - 1]


                ctrl_value = pid_ctrl(static_path, target_v,y_bias=1.0 if abs(ctrl_value_raw[2][1])==0.5 else 0)
            else:
                static_path = static_paths.reference_lines[veh.lane_idx - 1]
                ctrl_value = pid_ctrl(static_path, 15)
                # ctrl_value =[0,0]
            return ctrl_value

        if beha==4:#DOL
            return get_ctrl_value(t_dol,ctrl_value_dol,static_paths)
        if beha==10:#SUB
            return get_ctrl_value(t_sub,ctrl_value_sub,static_paths)
        if beha==2:#OOR
            return get_ctrl_value(t_oor,ctrl_value_oor,static_paths)
        if beha==0:
            return get_ctrl_value(t_dol,ctrl_value_dol,static_paths) #[0,0]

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

    def save_ego_info_tocsv(self):
        ego_csv_dict = {
            "x": self.x_list,
            "y": self.y_list,
            "phi": self.phi_list,
            "u": self.u_list,
            "acc": self.acc_list,
            "idx": self.idx_list,
        }
        df = pd.DataFrame(ego_csv_dict)
        file_name = 'ego'
        folder_path = "./projects/data/thesis/ch6/ego-avj"  # 替换为你的文件夹路径
        keyword = "avj3"
        keywords = [keyword]  # 替换为你的关键词列表
        file_extension = ".csv"  # 需要匹配的文件后缀
        str_ = ['a', 'b', 'c', 'd', 'e']

        file_num = len([
            f for f in os.listdir(folder_path)
            if f.endswith(file_extension) and any(keyword in f for keyword in keywords)
        ])
        df.to_csv(os.path.join(folder_path, str(file_name) + f"-{keyword}{str_[file_num]}.csv"), index=False,
                  encoding="utf-8")
        print("CSV 文件已保存：data.csv")
        self.list_clear()
    def save_traj_info_tocsv(self):
        traj_csv_dict = {
            "x": self.x_list,
            "y": self.y_list,
            "phi": self.phi_list,
            "u": self.u_list,
            "acc": self.acc_list,
            "idx": self.idx_list,
        }
        df = pd.DataFrame(traj_csv_dict)
        file_name = 'ab_veh'
        folder_path = "./projects/data/paper_conf/abnormal_beha"  # 替换为你的文件夹路径
        keyword = keyword_d[6]
        keywords = [keyword]  # 替换为你的关键词列表
        file_extension = ".csv"  # 需要匹配的文件后缀
        str_ = ['a', 'b', 'c', 'd', 'e']

        file_num = len([
            f for f in os.listdir(folder_path)
            if f.endswith(file_extension) and any('-'+keyword in f for keyword in keywords)
        ])
        df.to_csv(os.path.join(folder_path, str(file_name) + f"-{keyword}{file_num+1}.csv"), index=False,
                  encoding="utf-8")
        print("CSV 文件已保存：data.csv")
        self.list_clear()

    def list_clear(self):
        self.idx_list.clear()
        self.u_list.clear()
        self.acc_list.clear()
        self.y_list.clear()
        self.phi_list.clear()
        self.x_list.clear()
    def check_static_paths(self,stub,veh,id):
        lane_info = self.getLaneinfo(stub, veh.lane_id[:-1] + f'{id}')
        lane_points = lane_info.lane.center_line
        import matplotlib.pyplot as plt
        px = [i.x for i in lane_points]
        py = [i.y for i in lane_points]
        plt.plot(px, py)
        plt.scatter(veh.x, veh.y)
        plt.ylim(-300, 300)
        plt.show()


    def update_abnormal_veh_status(self,veh_id,i_beha,beha_status):#更新异常行为车状态，如果异常行为未完成，继续执行5s,
        self.abnormal_veh_status={'veh_id':veh_id,'i_beha':i_beha,'beha_status':beha_status}

    def check_abnormal_status(self,veh_values):
        if veh_values['abnormal_status']:
            status = veh_values['abnormal_status']['status']
            done = veh_values['abnormal_status']['beha_done']
            stop = veh_values['abnormal_status']['beha_stop']

        else:
            status, done, stop = 0, False, False
        return status,done,stop
    def save_veh_info(self,veh_info,veh_id):

        pos_info=veh_info[veh_id][0]
        mov_info=veh_info[veh_id][1]
        self.x_list.append(pos_info.point.x)
        self.y_list.append(pos_info.point.y)
        self.phi_list.append(pos_info.phi)
        self.u_list.append(mov_info.u)
        self.acc_list.append(mov_info.u_acc)
        try:
            self.idx_list.append(int(pos_info.lane_id[-1]))
        except:
            self.idx_list.append(0)






    def save_veh_values(self,file_path,veh_values,veh,abnormal_veh_dict,i):

        with open(os.path.join(file_path, 'ctrl_veh_values.pkl'), 'ab') as file:

            status, done, stop = self.check_abnormal_status(veh_values)
            ctrl_veh_info = {'i': i, 'veh_id': veh.id, 'ctrl_value': veh_values['control_value'],
                             'lane_id': veh.lane_id,'lane_idx': veh.lane_idx, 'junction_id': veh.junction_id,'dis_to_link': veh.dis_to_link_end, 'u': veh.u, 'phi': veh.phi,
                             'x': veh.x, 'y': veh.y, 'eval_value': veh_values['eval_value'],
                             'selected_id': veh.selected_path_id, 'ref_y':veh.ref_y,'ref_u':veh.ref_u,'ref_phi':veh.ref_phi,
                             'steer_raw': veh.steer_raw,'ttc':veh.TTC,'thw':veh.THW,'accel_raw':veh.accel_raw,
                             'vcl_dis':veh.vcl_real_dis,'vcl_u':veh.vcl_u,'safe_dis':veh.safe_dis,'vcl_lat_dis':veh.vcl_lat_dis,
                             'vehs_relation': veh_values['vehs_relation'],'bias_lat': veh.bias_lat,'y_bias': veh.y_bias,'center_y': veh.center_line_y,
                             'target_v': veh.target_v, 'step_tag': status, 'i_beha': veh.i_beha,'beha_num': veh.beha_num,
                             'LC_waitTime':veh.lane_change_time,'LC_motiva_times':veh.LC_motiva_times,'LC_deltaV':veh.LC_deltaV,
                             'LC_time': veh.LC_time,
                             'beha_time': veh.abnormal_run_time, 'done': done, }
            pickle.dump(ctrl_veh_info, file)
        if veh.id in list(abnormal_veh_dict.keys()):
            if done or stop:
                self.abnormal_veh_status = {}
                self.abnormal_veh_dict = {}
                self.i_beha = 0
                self.leader_id = ''
        print('id为{}，当前所在车道{}，dis_to_link:{:<3.2f}'.format(veh.id, veh.lane_id, veh.dis_to_link_end), '\n',
              "*" * 50)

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

    def ctrl_abnormal_veh(self,all_vehs_pos):
        if not self.abnormal_veh_status:
            beha_id_list = self.sampler_behavior()  # and False #采样异常行为
            if beha_id_list and self.ego_position_type=='lane':
                for i in beha_id_list:
                    print(f'发生异常行为：{abnormal_behv_str[i]}')

                self.case_info = self.construct_case(beha_id_list)  #todo 制造异常行为场景,单个异常行为

                abnormal_veh_dict =self.abnormal_veh_dict= self.find_abnormal_veh(beha_id_list, all_vehs_pos)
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
                abnormal_veh_dict=self.abnormal_veh_dict
            else:
                abnormal_veh_dict = {}
                print('未发生异常行为')
            return abnormal_veh_dict
        else:
            print('case_info:', self.case_info)
            return self.abnormal_veh_dict

    def make_jam_car(self,stub,all_vehs_pos):

        vehs_l_g= {}
        key_veh = list(filter(lambda d: d['id'] == self.vehicle_id, all_vehs_pos))[0]
        # vehs_l = [item for item in all_vehs_pos if 50 < key_veh['dis_to_link_end'] - item['dis_to_link_end']   < 100
        #           and item['lane_id'][:-1] == key_veh['lane_id'][:-1] ][:3]     #and item['lane_id'][-1] != '3'
        if not self.jam_vehs_l:
            jam_vehs_l = [item for item in all_vehs_pos if  100<item['x'] -key_veh['x']<600
                  and item['lane_id'][:-1] == key_veh['lane_id'][:-1] ]     #and item['lane_id'][-1] != '3'
            num=int(max(jam_vehs_l,key=lambda item:int(item['lane_id'][-1]))['lane_id'][-1])
            num=2
            for i in range(num):
                # if i==int(key_veh['lane_id'][-1]):continue
                vehs_l = [item for item in jam_vehs_l if  int(item['lane_id'][-1]) ==i+1]
                vehs_l=vehs_l[0] if vehs_l else []
                vehs_l_g[i+1]=vehs_l

            for key,item in vehs_l_g.items():
                if item==[]:continue
                self.control_veh(stub, item['id'], [-7, 0])
            self.jam_vehs_l=vehs_l_g
        else:
            for key,item in self.jam_vehs_l.items():
                if item == []: continue
                self.control_veh(stub, item['id'], [-7, 0])

        print('控制前车停车',self.jam_vehs_l)
    def construct_case(self,beha_list):
        v_ego,v_leader,lane_i_ego='','',''
        i =beha_list[0]
        if True:
            if i==1:
                v_ego=3
                v_leader=3
            if i in [2,3,4,5,6,7]:
                if i in [4,5]:...
                else:
                    v_ego=8
                if i==7:
                    lane_i_ego = 2
            if i in [8,9]:
                v_ego=10
        return {'v_ego':v_ego,'lane_i_ego':lane_i_ego,'v_leader':v_leader,'i_beha':beha_list,'test_veh_id':self.vehicle_id}



    def sampler_behavior(self):#被测车采样异常行为
        #根据被测车的车速选择异常行为集
        # beha_group_=[]
        beha_id_list = []

        ego_info=list(filter(lambda d: list(d.keys())[0] == self.vehicle_id, self.allvehs_info))[0]
        self.ego_info=ego_info
        # ego_info_u = ego_info[self.vehicle_id][1].u
        # if ego_info_u<3:beha_group_=self.beha_group['A']       #加塞cutin
        # if 3<ego_info_u<15.4:beha_group_=self.beha_group['B']      #0.7*22，向右换道overtake
        # if ego_info_u > 15.4: beha_group_ = self.beha_group['C']  # >0.7*22，
        r = random.random()
        for i,v in self.P_dict.items():
            if r< self.P_dict[i]:
                beha_id_list.append(i)
                print(f'采样概率：{r}，行为采样概率：{self.P_dict[i]}，采样行为：{abnormal_behv_str[i]}')
        beha_id_list_=sorted(beha_id_list,key=lambda i:self.P_dict[i],reverse=True)
        return beha_id_list_
    def get_case_leader_info(self):
        ego_lane_id = self.ego_info[self.vehicle_id][0].lane_id
        ego_dis_to_link = self.ego_info[self.vehicle_id][0].dis_to_lane_end
        leader_list = [veh for veh in self.allvehs_info if
                       list(veh.values())[0][0].lane_id == ego_lane_id and 0 > list(veh.values())[0][0].dis_to_lane_end - ego_dis_to_link > -40 and list(veh.keys())[0] !=self.vehicle_id]
        if leader_list:
            return leader_list[
                max(range(len(leader_list)), key=lambda idx: list(leader_list[idx].values())[0][0].dis_to_lane_end)]
            # try:
            #     return leader_list[max(range(len(leader_list)), key=lambda idx: list(leader_list[idx].values())[0][0].dis_to_lane_end)]
            # except:
            #     return {}
        else: return {}
    def judge_condition(self,i,veh_id):#异常行为触发条件
        '''
        case1:加塞：cutin
        case2:右侧超车：overtake
        '''
        condition1, condition2,condition3,conditon4 = False, False,False,False
        try:
            veh_info = list(filter(lambda d: list(d.keys())[0] == veh_id, self.allvehs_info))[0]
        except:return False
        ego_dis_to_lane = self.ego_info[self.vehicle_id][0].dis_to_lane_end
        ego_lane_id = self.ego_info[self.vehicle_id][0].lane_id
        ego_v = self.ego_info[self.vehicle_id][1].u
        veh_lane_id = veh_info[veh_id][0].lane_id
        veh_v=veh_info[veh_id][1].u
        veh_dis_to_end=veh_info[veh_id][0].dis_to_lane_end
        veh_Length = veh_info[veh_id][2].base_info.length
        veh_dis_to_lane=veh_info[veh_id][0].dis_to_lane_end
        leader_list = [veh for veh in self.allvehs_info if list(veh.values())[0][0].lane_id == ego_lane_id and 0>list(veh.values())[0][0].dis_to_lane_end - ego_dis_to_lane > -30]
        rleader_list = [veh for veh in self.allvehs_info if list(veh.values())[0][0].lane_id and int(list(veh.values())[0][0].lane_id[-1] ) == int(veh_lane_id[-1])+1
                       and 0 > list(veh.values())[0][0].dis_to_lane_end - veh_dis_to_lane > -30]
        veh_point = veh_info[veh_id][0].point
        ego_point = self.ego_info[self.vehicle_id][0].point
        ego_phi = self.ego_info[self.vehicle_id][0].phi
        fpoint_ = world_to_self_car(veh_point.x, veh_point.y, ego_point.x, ego_point.y, ego_phi)

        ego_veh_real_dis = abs(fpoint_[0]) - 0.5 * (self.ego_info[self.vehicle_id][2].base_info.length - veh_info[veh_id][2].base_info.length)


        t_THD_define=2
        d_threshold = (veh_v if veh_dis_to_lane > ego_dis_to_lane else ego_v) * t_THD_define   #veh车在ego后方,否则在ego前方
        d_threshold_limit=np.clip(d_threshold,25,40)
        if leader_list:
            leader = leader_list[max(range(len(leader_list)), key=lambda idx: list(leader_list[idx].values())[0][0].dis_to_lane_end)]
            leader_dis_to_lane = list(leader.values())[0][0].dis_to_lane_end
            leader_Length=list(leader.values())[0][2].base_info.length
            leader_u=list(leader.values())[0][1].u
        else:leader_dis_to_lane,leader_Length,leader_u=ego_dis_to_lane-100,5,30

        if rleader_list:
            rleader = rleader_list[
                max(range(len(rleader_list)), key=lambda idx: list(rleader_list[idx].values())[0][0].dis_to_lane_end)]
            rleader_dis_to_link = list(rleader.values())[0][0].dis_to_lane_end
            rleader_Length = list(rleader.values())[0][2].base_info.length
            rleader_u = list(rleader.values())[0][1].u
        else:rleader_dis_to_link,rleader_Length,rleader_u=veh_dis_to_lane-100,5,30
        ego_leader_real_dis = ego_dis_to_lane - leader_dis_to_lane - 0.5 * (leader_Length + self.ego_info[self.vehicle_id][2].base_info.length)
        veh_eleader_real_dis = veh_dis_to_lane - leader_dis_to_lane - 0.5 * (leader_Length + veh_Length)
        veh_rleader_real_dis= veh_dis_to_lane - rleader_dis_to_link - 0.5 * (rleader_Length + veh_Length)
        low_dis=10

        if i==1:#加塞
            if ego_leader_real_dis>3:condition1 = True
            if 0<np.sign(fpoint_[0])*ego_veh_real_dis < veh_Length: condition2 = True      #ego_leader_real_dis:测试车和前车的实际车距，veh_Length:待控车车长
            if abs(int(veh_lane_id[-1])-int(ego_lane_id[-1]))==1:condition3=True
            if condition1 and condition2 and condition3:return True
        elif i==2:#右侧超车
            if ego_leader_real_dis>15:condition1 = True
            if 0<np.sign(-fpoint_[0] )*ego_veh_real_dis<d_threshold_limit:condition2=True
            if int(veh_lane_id[-1])==int(ego_lane_id[-1]) and int(veh_lane_id[-1])<3:condition3=True    #todo 有报错:out of range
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
            if abs(int(veh_lane_id[-1])-int(ego_lane_id[-1]))<2:condition2=True
            if condition1 and condition2 :
                print('压线车id:',list(veh_info.keys())[0])
                return True
        elif i==5:#骑线行驶
            if low_dis<np.sign(fpoint_[0])*ego_veh_real_dis < d_threshold_limit:condition1=True
            if abs(int(veh_lane_id[-1]) - int(ego_lane_id[-1]))<=1: condition2 = True
            if condition1 and condition2:
                print('骑线车id:',list(veh_info.keys())[0])
                return True
        elif i==6:#变速行驶
            if low_dis<np.sign(fpoint_[0])*ego_veh_real_dis < d_threshold_limit:condition1=True
            if abs(int(veh_lane_id[-1])-int(ego_lane_id[-1]))<2: condition2 = True
            if condition1 and condition2 :
                print('变速车id:',list(veh_info.keys())[0])
                return True
        elif i==7:#慢车道高速行驶
            if 0<np.sign(-fpoint_[0])*ego_veh_real_dis < d_threshold_limit:condition1=True
            if int(veh_lane_id[-1]) - int(ego_lane_id[-1])==1 and int(veh_lane_id[-1])==3: condition2 = True
            if condition1 and condition2:
                print('慢车道高速车id:',list(veh_info.keys())[0])
                return True
        elif i==8:#快车道慢速行驶
            if low_dis<np.sign(fpoint_[0])*ego_veh_real_dis < d_threshold_limit:condition1=True
            if int(veh_lane_id[-1]) == int(ego_lane_id[-1])==1: condition2 = True
            if condition1 and condition2 :
                print('快车道慢速车id:',list(veh_info.keys())[0])
                return True
        elif i==9:#快车道停车
            if low_dis<np.sign(fpoint_[0])*ego_veh_real_dis < d_threshold_limit:condition1=True
            if int(veh_lane_id[-1]) == int(ego_lane_id[-1])==1: condition2 = True
            if condition1 and condition2 :
                print('快车道停车id:',list(veh_info.keys())[0])
                return True
        elif i==10:#急刹车
            if low_dis<np.sign(fpoint_[0])*ego_veh_real_dis < d_threshold_limit:condition1=True
            if abs(int(veh_lane_id[-1])-int(ego_lane_id[-1]))<2: condition2 = True
            if veh_v > 4: condition3 = True
            if condition1 and condition2 and condition3:
                print('急刹车id:',list(veh_info.keys())[0])
                return True
        elif i==14:#不按导向行驶
            if 0<np.sign(fpoint_[0])*ego_veh_real_dis < d_threshold_limit:condition1=True
            try:
                if abs(int(veh_lane_id[-1])-int(ego_lane_id[-1]))<2: condition2 = True
            except:condition2 = False
            if veh_dis_to_end < 50: condition3 = True
            if condition1 and condition2 and condition3:
                print('不按导向id:',list(veh_info.keys())[0])
                return True

        else:
            return False


    def find_abnormal_veh(self,beha_id_list,all_vehs_pos):#寻找异常行为被控车
        abnormal_veh_dict={}
        candi_vehs=self.get_ctrl_vehs(all_vehs_pos,6)
        # candi_vehs_=list(candi_vehs)[0]+list(candi_vehs)[1]
        veh_list=[veh for veh in candi_vehs if veh !=self.vehicle_id]   #self.vehicle_id_list_new
        for i in beha_id_list:

            veh=[veh for veh in veh_list if self.judge_condition(i,veh )] #candi_vehs,self.vehicle_id_list_new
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


    def load_pkl(self,file_name,ctrl_id='')->dict:
        # pkl_name={1:'ctrl_vehs.pkl',2:'ctrl_veh_values.pkl',3:'data.pkl'}
        pkl_name = { 2: 'ctrl_veh_values.pkl'}
        ctrl_id=self.vehicle_id if ctrl_id in ['ego','测试车辆1'] else ctrl_id
        # pkl_name = {1:'ctrl_vehs.pkl',2: 'ctrl_veh_values.pkl'}
        cul_stats = True
        pr_start,pr_end=0,600
        ctrl_vehs,y_ref_list,v_ref_list,phi_ref_list,center_y_list=[],[],[],[],[]
        acc_raw_list, steer_raw_list, vcl_dis_list, vcl_u_list, lane_id_list, i_beha_list = [], [], [], [], [], []
        i_list,acc_list,v_list,phi_list,rel_dis_list,y_list,steer_list,selected_id_list=[],[],[],[],[],[],[],[]
        x_list,lane1_val_list,lane2_val_list,lane3_val_list,ttc_s_list=[],[],[],[],[]
        # safe_list,traffic_list,J_list= {1:[],2:[],3:[]},{1:[],2:[],3:[]},{1:[],2:[],3:[]}
        safe_list, traffic_list, J_list={},{},{}
        for i in range(1,7):
            safe_list[i], traffic_list[i], J_list[i]=[],[],[]
        add_num=10
        vcl_dis_statics, u_statics = [[] for i in range(self.ctrl_vnum+add_num)], [[] for i in range(self.ctrl_vnum+add_num)]
        LC_times_statics, lat_bias_statics = [[] for i in range(self.ctrl_vnum+add_num)], [[] for i in range(self.ctrl_vnum+add_num)]
        beha_statics = [[] for i in range(self.ctrl_vnum+add_num)]
        ttc_list,thw_list=[[] for i in range(self.ctrl_vnum+add_num)],[[] for i in range(self.ctrl_vnum+add_num)]
        acc_statics_list = [[] for i in range(self.ctrl_vnum + add_num)]
        #换道：和MOBIL对比
        LC_motiva_list= [[] for i in range(self.ctrl_vnum + add_num)]
        LC_time_list=[[] for i in range(self.ctrl_vnum + add_num)]
        LC_deltaV_list = [[] for i in range(self.ctrl_vnum + add_num)]


        print('pop_num', self.pop_num)
        #'Acceleration':(acc_list,vcl_u_list,vcl_dis_list,acc_raw_list)
        #'Steer': (steer_list,steer_raw_list)
        value_dict_list=[{'Acceleration':(acc_list),'Velocity':(v_list,v_ref_list)},{'Y_coordinate': (y_list,y_ref_list), 'Phi': (phi_list,phi_ref_list)},{'Steer': (steer_list), 'Selected_Path_Id': (lane_id_list,selected_id_list)},
                         {'Lane1_evaluation': (safe_list[1],traffic_list[1]), 'Lane2_evaluation': (safe_list[2],traffic_list[2])},{'Lane3_evaluation': (safe_list[3],traffic_list[3]), 'Evaluation_Value': (J_list[1],J_list[2],J_list[3],)},{'Y_bias':(y_list,center_y_list),'I_beha':(i_beha_list)},]
        var_unit_dict={'Acceleration':' [m/s^2]','Velocity':' [m/s]','Y_coordinate':' [m]','Phi':'[deg]','Steer':'[deg]','Selected_Path_Id':'','Offset_Lat':' [m]','Offset_Velocity':' [m/s]','Lane1':'','Lane2':'','Lane3':'','Evaluation_Value':'','Y_bias':'[m]'}
        var_unit_dict = {'Acceleration': ' (m/s^2)', 'Velocity': ' (m/s)', 'Y_coordinate': ' (m)', 'Phi': '(deg)', 'Steer': '(deg)',
                         'Selected_Path_Id': '', 'Offset_Lat': ' (m)', 'Offset_Velocity': ' (m/s)', 'Lane1_evaluation': '', 'Lane2_evaluation': '',
                         'Lane3_evaluation': '', 'Evaluation_Value': '', 'Y_bias':' (m)','I_beha':''}
        label_dict = dict(Acceleration=['加速度', '前车速度','前车距离'], Velocity=['车速', '参考车速'], Y_coordinate=['横向坐标', '参考横向坐标','前车距离'],
                          Phi=['朝向角', '参考朝向角'], Steer=['方向盘转角'], Selected_Path_Id=['选择路径id','当前路径'],Lane1=['安全值','通行效率值'],
                          Lane2=['安全值','通行效率值'],Lane3=['安全值','通行效率值'],Evaluation_Value=['车道1','车道2','车道3'],)
        label_dict_en = dict(Acceleration=['Acceleration','Ref_Acc', 'U_Leader','Dis_Leader'], Velocity=['Velocity', 'Ref_Velocity'], Y_coordinate=['Y_coordinate', 'Ref_Y','Dis_Leader'],
                          Phi=['Phi', 'Ref_Phi'], Steer=['Steer','Ref_Steer'], Selected_Path_Id=['Lane Id','Selected_Path_Id'],Lane1_evaluation=['Safety Value','Traffic Efficiency Value'],
                          Lane2_evaluation=['Safety Value','Traffic Efficiency Value'],Lane3_evaluation=['Safety Value','Traffic Efficiency Value'],
                             Evaluation_Value=['Lane1','Lane2','Lane3'],Y_bias=['Y_Coordinate','Center_Y'],I_beha=['I_Beha'])

        ctrl_id=ctrl_id
        def plot_sub_single(axs,i,key,*args):
            import matplotlib.pyplot as plt
            plt.rcParams['font.sans-serif'] = ['SimHei']  # 指定默认字体
            plt.rcParams['axes.unicode_minus'] = False  # 解决保存图像是负号'-'显示为方块的问题

            for i_,value in enumerate(args):
                if key=='Acceleration' and i_==2 and False:
                    p = axs[i].twinx()
                    p.plot(i_list, value,c='green', label=f'{label_dict_en[key][i_]}')
                    p.set_ylim(0, 100)
                    p.set_ylabel('前车距离 [m]')
                    p.legend()
                else:
                    clip_limit=[0,len(value)]
                    if key=='I_beha':
                        value=[item if item>0 else None for item in value]
                        axs[i].scatter(i_list[:len(value)],value,label=f'{label_dict_en[key][i_]}')
                    elif key == 'Acceleration':
                        # if self.abnormal_work:
                        axs[i].plot(i_list[clip_limit[0]:clip_limit[1]], value[clip_limit[0]:clip_limit[1]], label=f'{label_dict_en[key][i_]}')
                    elif key == 'Velocity':
                        # if self.abnormal_work:
                        axs[i].plot(i_list[clip_limit[0]:clip_limit[1]], value[clip_limit[0]:clip_limit[1]], label=f'{label_dict_en[key][i_]}')
                    elif key=='Lane1_evaluation':
                        if i_==0:continue
                        # if self.abnormal_work:
                        axs[i].plot(i_list[clip_limit[0]:clip_limit[1]], value[clip_limit[0]:clip_limit[1]], label=f'{label_dict_en[key][i_]}')
                        # else:axs[i].plot(i_list[:len(value)],value,label=f'{label_dict_en[key][i_]}')
                    elif key=='Y_bias':

                            axs[i].plot(i_list[clip_limit[0]:clip_limit[1]], value[clip_limit[0]:clip_limit[1]], label=f'{label_dict_en[key][i_]}')
                        # else:axs[i].plot(i_list[:len(value)],value,label=f'{label_dict_en[key][i_]}')
                    elif key=='Y_coordinate':
                        axs[i].plot(i_list[clip_limit[0]:clip_limit[1]], value[clip_limit[0]:clip_limit[1]], label=f'{label_dict_en[key][i_]}')
                        # else:axs[i].plot(i_list[:len(value)],value,label=f'{label_dict_en[key][i_]}')
                    else:
                        axs[i].plot(i_list[:len(value)],value,label=f'{label_dict_en[key][i_]}')
                    axs[i].set_title(key+' Plot')
                    axs[i].set_xlabel('Steps')
                    axs[i].set_ylabel(key+var_unit_dict[key])

            axs[i].legend()
            axs[i].grid(True)


        def plot(num):
            import matplotlib.pyplot as plt
            # fig, axs = plt.subplots(len(value_dict))
            fig, axs = plt.subplots(2)
            i=0
            for key,value in value_dict.items():
                if isinstance(value,list):
                    plot_sub_single(axs, i, key, value)
                if isinstance(value,tuple):
                    plot_sub_single(axs,i,key,*value)

                if key == 'Selected_Path_Id': plt.ylim(top=0, bottom=4)
                try:
                    print(f'{key}列表长度；{np.array(value).shape}')
                except:continue
                i+=1


            # plt.text(f'受控车辆{ctrl_id}',horizontalalignment='left', verticalalignment='top')

            plt.tight_layout()
            plt.savefig(os.path.join(document_name,f'{ctrl_id}_{num}.png'))
            # plt.show()
            # time.sleep(1)
            # plt.close()

        for key,pkl_name_selected in pkl_name.items():
            document_name='./projects/pkl/'+file_name
            file_path = os.path.join(document_name, pkl_name_selected)
            # ctrl_id = 'npc16'
            with open(file_path, 'rb') as file:
                if key==3:continue
                if pkl_name_selected!='ctrl_vehs.pkl':
                    step=0
                    while True:
                        try:#9.24新加了保存x,y及后面的信息,0103-4530-3707后，J_value替换成了eval_value，有J值，eval_safe和eval_traffic值
                            data=pickle.load(file)  #if key==3: print(data['i'],data['all_vehs_pos'][0]['id'],data['allvehs_info'][0].id)
                            def process_veh_data():

                                # [item.tolist() for item in data['ctrl_value']]
                                if data['veh_id'] not in ctrl_vehs: #if data['i']==1:
                                    ctrl_vehs.append(data['veh_id'])    #后面添加的控制车辆没有在列表中

                                if data['i'] > 1 and cul_stats:
                                    idx=ctrl_vehs.index(data['veh_id'])
                                    # if ttc_list[idx]
                                    if idx<len(ttc_list):
                                        ttc_list[idx].append(data['ttc'])
                                        thw_list[idx].append(data['thw'])
                                        vcl_dis_statics[idx].append(data['vcl_dis'])
                                        if 0<data['u']<data['ref_u']*1.1:
                                            u_statics[idx].append(data['u'])
                                        LC_times_statics[idx].append(data['eval_value']['lane_change_times'])
                                        lat_bias_statics[idx].append(data['bias_lat'])
                                        beha_statics[idx].append(data['i_beha'])
                                        acc_statics_list[idx].append(data['ctrl_value'][0])
                                        LC_time_list[idx].append(data['LC_time'])
                                        try:
                                            LC_motiva_list[idx].append(data['LC_motiva_times'])
                                            LC_deltaV_list[idx].append(data['LC_deltaV'])
                                        except:...




                                if key==2 and data['veh_id']==ctrl_id:#npc144,ego

                                    if data['i'] in range(pr_start,pr_end):
                                        print('=' * 200)
                                        try:
                                            print(data['i'],data['veh_id'],'ctrl_value:{:.3f},{:.3f},steer_raw:{:.3f},acc_raw:{:.3f}'.format(data['ctrl_value'][0],data['ctrl_value'][1],data['steer_raw'],data['accel_raw']),
                                                  'x:{:.3f},y:{:.3f},u:{:.3f},phi:{:.3f}'.format(data['x'],data['y'],data['u'],data['phi']),
                                               'lane_id:',data['lane_id'],'junction_id:',data['junction_id'],'dis_to_link:',data['dis_to_link'],'bias_lat:',round(data['bias_lat'],2),'bias_y:',round(data['y_bias'],2),'ttc:',round(data['ttc'],2),'thw:',round(data['thw'],2),
                                                  '参考路径y:{:.3f},参考路径phi:{:.3f},参考路径u:{:.3f}'.format(data['ref_y'],data['ref_phi'],data['ref_u']),'\n'
                                                 'vcl_dis:{:.3f},vcl_u:{:.3f}'.format(data['vcl_dis'],data['vcl_u']),'safe_dis:',data['safe_dis'],'vcl_lat_dis:',data['vcl_lat_dis'],
                                                  'selected_id:',data['selected_id'],'LC_time:',data['LC_waitTime'],'eval_value:',data['eval_value'],
                                                  'step_tag:',data['step_tag'],'i_beha:',data['i_beha'],'beha_time:',data['beha_time'],'done:',data['done'],'beha_num:',data['beha_num'],'\n',
                                                  'vehs_relation_lane1:',data['vehs_relation']['v1l'],data['vehs_relation']['v1f'],'\n',)
                                                  # 'vehs_relation_lane2:',data['vehs_relation']['v2l'],data['vehs_relation']['v2f'],'\n',
                                                  # 'vehs_relation_lane3:',data['vehs_relation']['v3l'],data['vehs_relation']['v3f'])
                                        except:...
                                    i_list.append(data['i'])
                                    acc_list.append(data['ctrl_value'][0])
                                    acc_raw_list.append(data['accel_raw'])
                                    try:
                                        if data['lane_id']:

                                            try:
                                                car_leader = data['vehs_relation']['v{}l'.format(str(data['lane_idx']))]
                                                rel_dis_list.append(
                                                    (car_leader['x'] if car_leader else data['x'] + 60) - data['x'])
                                                lane_id_list.append(data['lane_idx'])
                                            except:
                                                car_leader = data['vehs_relation']['v{}l'.format(str(int(data['lane_id'][-1])))]
                                                rel_dis_list.append((car_leader['x'] if car_leader else data['x'] + 60) - data['x'])
                                                lane_id_list.append(int(data['lane_id'][-1]))
                                        else:
                                            rel_dis_list.append(100)
                                            lane_id_list.append(0)

                                    except:...
                                    vcl_dis_list.append(data['vcl_dis'])
                                    x_list.append(data['x'])
                                    y_list.append(data['y'])
                                    y_ref_list.append(data['ref_y'])
                                    center_y_list.append(data['center_y'])
                                    i_beha_list.append(data['i_beha'])
                                    v_list.append(data['u'])
                                    vcl_u_list.append(data['vcl_u'])
                                    v_ref_list.append(data['ref_u'])
                                    ttc_s_list.append(data['ttc'])
                                    ref_phi=data['ref_phi'] if abs(data['ref_phi']-data['phi'])<math.pi else  data['ref_phi']-np.sign(data['ref_phi'])*2*math.pi
                                    phi_ref_list.append(ref_phi*180/math.pi)
                                    phi_list.append(data['phi']*180/math.pi)
                                    steer_list.append(data['ctrl_value'][1]*180/math.pi)
                                    steer_raw_list.append(data['steer_raw'])
                                    selected_id_list.append(data['selected_id'])
                                    J_value=data['eval_value']['J_value']
                                    try:
                                        lane1_val_list.append(J_value[1])
                                        lane2_val_list.append(J_value[2])
                                        lane3_val_list.append(J_value[3])
                                    except:
                                        lane1_val_list.append(0.)
                                        lane2_val_list.append(0.)
                                        lane3_val_list.append(0.)


                                    J_d=data['eval_value']
                                    for _, item in J_d['val_safe'].items():
                                        safe_list[_].append(item)
                                    for _, item in J_d['val_traffic'].items():
                                        traffic_list[_].append(item)
                                    for _, item in J_d['J_value'].items():
                                        J_list[_].append(item)
                            def process_static_data():
                                if key == 2 and step<10:
                                    with open(os.path.join(document_name, 'bias.csv'),mode= 'a', newline='') as file1:
                                        writer=csv.writer(file1)
                                        writer.writerow([step,data['veh_id'],data['bias_lat'],data['bias_v']])
                                if step==10:print('保存csv成功')

                            process_veh_data()
                            # process_static_data()
                            step+=1
                            # if step>10:break

                        except EOFError:break
                    data_csv= {
                        "x":x_list,
                        "y":y_list,
                        "u":v_list,
                        "phi":phi_list,
                        "acc":acc_list,
                        "steer":steer_list,
                        "ref_y":y_ref_list,
                        "ref_u":v_ref_list,
                        "ref_phi":phi_ref_list,
                        "dis":rel_dis_list,
                        "leader_u":vcl_u_list,
                        "lane_Idx":lane_id_list,
                        "sel_Idx":selected_id_list,
                        "center_y":center_y_list,
                        "ttc":ttc_s_list
                        # "lane1_val":lane1_val_list,
                        # "lane2_val":lane2_val_list,
                        # "lane3_val":lane3_val_list,
                    }
                    if self.save_veh_data:
                        df=pd.DataFrame(data_csv)
                        # path="./projects/data/thesis/ch6"
                        path = "./projects/data/thesis/ch6"
                        df.to_csv(os.path.join(path,str(file_name)+"-data.csv"), index=False, encoding="utf-8")
                        print("CSV 文件已保存：data.csv")

                    print('控制车辆数量：',len(ctrl_vehs),'\n','车辆列表：',ctrl_vehs)
                    #todo
                    if cul_stats:
                        vcl_dis_raw=[np.min(item) for item in vcl_dis_statics if item and np.min(item)>1]
                        vcl_dis_std = [np.std(item) for item in vcl_dis_statics if item and np.min(item) > 1]
                        u_mean_raw = [np.mean(item) for item in u_statics if item]
                        u_max_raw = [np.max(item) for item in u_statics if item]
                        u_min_raw = [np.min(item) for item in u_statics if item]
                        u_std_raw= [np.std(item) for item in u_statics if item]
                        LC_times_raw = [np.max(item) for item in LC_times_statics if item]
                        lat_bias_raw = [np.mean(item) for item in lat_bias_statics if item]
                        temp_ttc = [[item_ for item_ in item if item_ > 0] for item in ttc_list if item]
                        ttc_raw=[np.min(item) for item in temp_ttc if item]
                        temp_thw = [[item_ for item_ in item if item_ > 0] for item in thw_list if item]
                        thw_raw=[np.min(item) for item in temp_thw if item]
                        beha_raw = [len(set(item))-1 for item in beha_statics if item]
                        beha_i_raw = [(ctrl_vehs[idx], set(item)) for idx, item in enumerate(beha_statics) if
                                      len(set(item)) >= 2]
                        for item in beha_i_raw:
                            item[1].remove(0)
                        acc_statics_std=[np.std(item) for item in acc_statics_list if item]
                        LC_deltaV_max=[np.max(item) for item in LC_deltaV_list if item]
                        LC_time_max=[np.max(item) for item in LC_time_list if item]
                        LC_motiva_max=np.array([np.max(item) for item in LC_motiva_list if item])

                        vcl_dis_mean = np.mean(vcl_dis_raw)
                        vcl_dis_stdmean = np.mean(vcl_dis_std)
                        u_mean = np.mean(u_mean_raw)
                        u_max = np.max(u_max_raw)
                        u_min = np.min(u_min_raw)
                        u_stdmean=np.mean(u_std_raw)
                        acc_stdmean=np.mean(acc_statics_std)
                        LC_times_mean = np.mean(LC_times_raw)
                        try:
                            if [item for item in LC_time_max if item]:
                                LC_time_mean=np.mean([item for item in LC_time_max if item])

                                LC_success_rate=np.mean(np.array([item for item in LC_times_raw ])/np.array([item for item in LC_motiva_max ]))

                                LC_deltaV_mean=np.mean([item for item in LC_deltaV_max if item])

                            else: LC_time_mean,LC_success_rate,LC_deltaV_mean=0,0,0
                        except:...
                        lat_bias_mean=np.mean(lat_bias_raw)

                        beha_times=np.sum(beha_raw)

                        # u_mean,u_max,u_min,u_max_raw=0,0,0,0


                        print(
                            f'前车距离均值{vcl_dis_mean}，速度均值{u_mean}，速度最大值{u_max}，速度最小值{u_min},换道次数{LC_times_mean},横向偏置{lat_bias_mean},异常行为次数{beha_times}')
                        for item in beha_i_raw:
                            print('=' * 100)
                            print(f'{item[0]} 发生以下异常行为：')
                            for i_beha in item[1]:
                                print(i_beha,':',abnormal_behv_str[i_beha],'采样概率；',self.P_dict[i_beha])
                            print('=' * 100)
                    else:
                        vcl_dis_mean , u_mean , u_max , u_min , LC_times_mean ,lat_bias_mean,beha_times = 0,0,0,0,0,0,0
                        ttc_raw , thw_raw , u_max_raw ,lat_bias_raw ,LC_times_raw, vcl_dis_raw,beha_raw = 0,0,0,0,0,0,0
                    # list_test=[range(6) for i in range(6)]
                    combined_value=[]
                    try:

                        combined_value.append(
                            np.array([vcl_dis_mean, u_mean, u_stdmean,
                                      acc_stdmean, lat_bias_mean,
                                      LC_times_mean,
                                      LC_success_rate, LC_time_mean,
                                      LC_deltaV_mean]).T)
                        print('dis,v_mean,v_std,acc,lat_bias,LC_times,LC_success_rate,LC_time,LC_deltaV', np.mean(combined_value, axis=0))
                    except:...
                    # save_csv('static_data',combined_value)

                    for num,value_dict in enumerate(value_dict_list):
                        ...
                        plot(num+1)


                if pkl_name_selected=='ctrl_vehs.pkl':
                    data = pickle.load(file)
                    print(data['ctrl_vehs'])
        if False:
            return dict(vcl_dis_mean=vcl_dis_mean,u_mean=u_mean,u_max=u_max,u_min=u_min,u_stdmean=u_stdmean,
                    acc_stdmean=acc_stdmean,lat_bias_mean=lat_bias_mean,LC_times_mean=LC_times_mean,
                    LC_success_rate=LC_success_rate,LC_time_mean=LC_time_mean,LC_deltaV_mean=LC_deltaV_mean,
                    beha_times=beha_times,ttc=ttc_raw,thw=thw_raw,u_max_raw=u_max_raw,
                    lat_bias_raw=lat_bias_raw,LC_times_raw=LC_times_raw,vcl_dis_raw=vcl_dis_raw,beha_raw=beha_raw)
        else:
            return data_csv

    def simulation_start(self,stub):
        startResp = stub.Init(simulation_pb2.InitReq(task_id=self.task_id, record_id=self.record_id),
                              metadata=self.metadata)
        self.simulation_id = startResp.simulation_id


    def step(self,stub):
        time_begin=time.time()
        try:
            stepResult = stub.Step(simulation_pb2.StepReq(
                simulation_id=self.simulation_id), metadata=self.metadata)
            print('stepResult:', stepResult.message)
            if stepResult.code ==1001 or stepResult.code ==1002:
                print(f"仿真结束,状态：{stepResult.message}")
                return True
            else:return False
        except Exception as e:print('step_error:', e)
        print('*' * 100)
        time_end=time.time()
        print(f'step消耗时间为{time_end-time_begin}s')

    def simulation_stop(self,stub):
        stub.Stop(simulation_pb2.StopReq(
            simulation_id=self.simulation_id), metadata=self.metadata)


    def getMapinfo(self,stub_map):
        map_info = stub_map.GetHdMap(scenario_pb2.GetHdMapReq(
            simulation_id=self.simulation_id, ), metadata=self.metadata)
        return map_info
    def getNavinfo(self,stub,vehicle_id):
        nav_info=stub.GetVehicleNavigationInfo(simulation_pb2.GetVehicleNavigationInfoReq(
            simulation_id=self.simulation_id, vehicle_id=vehicle_id), metadata=self.metadata)
        return nav_info
    def getPlaninfo(self,stub,vehicle_id):
        plan_info=stub.GetVehiclePlanningInfo(simulation_pb2.GetVehiclePlanningInfoReq(
            simulation_id=self.simulation_id, vehicle_id=vehicle_id), metadata=self.metadata)
        return plan_info
    def getCurState(self,stub,junction_id):
        curr_state=stub.GetCurrentStage(simulation_pb2.GetCurrentStageReq(
            simulation_id=self.simulation_id, junction_id=junction_id), metadata=self.metadata)
        return curr_state
    def getMovelist(self,stub,junction_id):
        move_list=stub.GetMovementList(simulation_pb2.GetMovementListReq(
            simulation_id=self.simulation_id, junction_id=junction_id), metadata=self.metadata)
        return move_list
    def getMovesig(self,stub,movement_id):
        move_sig=stub.GetMovementSignal(simulation_pb2.GetMovementSignalReq(
            simulation_id=self.simulation_id, movement_id=movement_id), metadata=self.metadata)
        return move_sig
    def getPedlist(self,stub):
        ped_list=stub.GetPedIdList(simulation_pb2.GetPedIdListReq(
            simulation_id=self.simulation_id), metadata=self.metadata)
        return ped_list
    def getPedBase(self,stub,ped_id_list):
        ped_base=stub.GetPedBaseInfo(simulation_pb2.GetPedBaseInfoReq(
            simulation_id=self.simulation_id,ped_id_list=ped_id_list), metadata=self.metadata)
        return ped_base

    def getNMVlist(self,stub):
        NMV_list=stub.GetNMVIdList(simulation_pb2.GetNMVIdListReq(
            simulation_id=self.simulation_id), metadata=self.metadata)
        return NMV_list
    def getNMVbase(self,stub,nmv_id_list):
        NMV_base=stub.GetNMVBaseInfo(simulation_pb2.GetNMVBaseInfoReq(
            simulation_id=self.simulation_id,nmv_id_list=nmv_id_list), metadata=self.metadata)
        return NMV_base
    def getSeginfo(self,stub,seg_id)->list:
        seg_info=stub.GetSegment(simulation_pb2.GetSegmentReq(
            simulation_id=self.simulation_id, segment_id=seg_id), metadata=self.metadata)
        checkError(seg_info.error)
        return seg_info
    def getLinkinfo(self,stub,link_id)->list:
        link_info=stub.GetLink(simulation_pb2.GetLinkReq(
            simulation_id=self.simulation_id, link_id=link_id), metadata=self.metadata)
        checkError(link_info.error)
        return link_info
    def getLaneinfo(self,stub,lane_id)->list:
        lane_info = stub.GetLane(simulation_pb2.GetLaneReq(
            simulation_id=self.simulation_id,lane_id=lane_id), metadata=self.metadata)
        checkError(lane_info.error)
        return lane_info
    def getallvehicle(self,stub)->list:
        all_vehicles_id=stub.GetVehicleIdList(simulation_pb2.GetVehicleIdListReq(
            simulation_id=self.simulation_id), metadata=self.metadata)
        test_vehicles_id=stub.GetTestVehicleIdList(simulation_pb2.GetTestVehicleIdListReq(
            simulation_id=self.simulation_id), metadata=self.metadata)
        all_vehicles_id=all_vehicles_id.list
        test_vehicles_id=test_vehicles_id.list
        veh_base_info=stub.GetVehicleBaseInfo(simulation_pb2.GetVehicleBaseInfoReq(
            simulation_id=self.simulation_id,id_list=all_vehicles_id), metadata=self.metadata)
        veh_base_info=veh_base_info.info_dict
        veh_pos_info = stub.GetVehiclePosition(simulation_pb2.GetVehiclePositionReq(
            simulation_id=self.simulation_id, id_list=all_vehicles_id), metadata=self.metadata)
        veh_pos_info=veh_pos_info.position_dict
        veh_mov_info = stub.GetVehicleMovingInfo(simulation_pb2.GetVehicleMovingInfoReq(
            simulation_id=self.simulation_id, id_list=all_vehicles_id), metadata=self.metadata)
        veh_mov_info=veh_mov_info.moving_info_dict

        return all_vehicles_id,test_vehicles_id,veh_base_info,veh_pos_info,veh_mov_info
    def getallpeds(self,stub)->list:

        all_peds_id = stub.GetVehicleIdList(simulation_pb2.GetPedIdListReq(
            simulation_id=self.simulation_id), metadata=self.metadata)
        all_peds_id=all_peds_id.list

        ped_base_info = stub.GetPedBaseInfo(simulation_pb2.GetPedBaseInfoReq(
            simulation_id=self.simulation_id, ped_id_list=all_peds_id), metadata=self.metadata)
        ped_base_info = ped_base_info.base_info_dict

        return ped_base_info

    def get_allvehs_position(self,stub)->tuple:
        id,test_id,base,pos,mov = self.getallvehicle(stub)
        if self.vehicle_id not in test_id:
            #===============测试车辆在api列表中没有
            print(test_id,self.vehicle_id)
            self.vehicle_id=test_id[0]

        self.key_veh=key_veh = pos.get(self.vehicle_id)
        if key_veh.segment_id:
            allvehs_info = [{k:(pos[k],mov[k],base[k])} for k in pos if pos[k].segment_id == key_veh.segment_id]
        else:
            allvehs_info = [{k: (pos[k], mov[k], base[k])} for k in pos if pos[k].junction_id == key_veh.junction_id and True]

        return allvehs_info



    def control_veh(self,stub, vehicle_id, control_value:list):
        time_begin=time.time()
        print("车辆id:{},control_value:{:2.3f},{:.3f}".format(vehicle_id,control_value[0],control_value[1]))
        vehicleControleReult = stub.SetVehicleControlInfo(simulation_pb2.SetVehicleControlInfoReq(
            simulation_id=self.simulation_id, vehicle_id=vehicle_id,
            lon_acc=control_value[0], ste_wheel=control_value[1]), metadata=self.metadata)
        time_end=time.time()
        print('control_veh 花费时间{:<1.4f}s'.format(time_end-time_begin))

    def get_veh_info(self,stub,vehicle_id)->object:
        vehicle = stub.GetVehiclePosition(simulation_pb2.GetVehiclePositionReq(
            simulation_id=self.simulation_id, id_list=[vehicle_id]), metadata=self.metadata)
        vehicle=vehicle.position_dict
        veh_mov_info = stub.GetVehicleMovingInfo(simulation_pb2.GetVehicleMovingInfoReq(
            simulation_id=self.simulation_id, id_list=[vehicle_id]), metadata=self.metadata)
        veh_mov_info = veh_mov_info.moving_info_dict


        return (vehicle,veh_mov_info)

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

    def built_file_dir(self,file_type='csv'):
        current_time = time.strftime("%Y%m%d%H%M%S").replace(':', '')
        folder_name = current_time.replace(':', '')[:-2]  # 移除时间字符串中的冒号，用于文件夹命名
        if file_type=='csv':folder_path = f"./projects/csv/{folder_name}-{self.task_id}-{self.record_id}"  # 文件夹路径
        if file_type=='pkl':folder_path = f"./projects/pkl/{folder_name}-{self.task_id}-{self.record_id}"  # 文件夹路径
        # 创建一个以当前时间命名的文件夹
        if self.old_file_path == '':
            os.makedirs(folder_path)
            self.old_file_path = folder_path
        return self.old_file_path

    def save_data(self):
        self.save_time += 1
        if self.save_time % 2 == 0:
            self.data_num += 1
            files_path = self.built_file_dir()
            for veh in self.vehicle_id_list_new:
                file_name = f'values_{veh}.csv'
                file_path = os.path.join(files_path, file_name)
                with open(file_path, mode='a+', newline='') as file:
                    writer = csv.writer(file)
                    if veh not in self.used_names_list:
                        writer.writerow(self.set_data_title())
                        self.used_names_list.append(veh)
                    writer.writerow(self.set_data(veh))
                    file.close()

    def set_data_title(self) -> list:
        title = ['time','x','y','phi','u','v','w','acc_lon','acc_lat','acc_w','acce_des','theta_des','static_path_num',
            'static_path_index_des', 'lane_id','lat_bias_des','lateral_position','eva_traffic','eva_safety',
            'dis_2_veh_1l','dis_2_veh_1f','dis_2_veh_2l','dis_2_veh_2f','dis_2_veh_3l','dis_2_veh_3f']
        return title

    def set_data(self, ego: Surr) -> list:
        acce_des = ego.control_value[0]  # 'acce_des',
        theta_des = ego.control_value[1]  # 'theta_des',
        static_path_num = len(ego.static_paths),  # 'static_path_num',
        static_path_index_des = ego.selected_id,  # 'static_path_index_des',
        lat_bias_des = ego.bias_lat
        lateral_position = 0  # 'lateral_position',
        eva_traffic = ego.eval_value  # 'eva_traffic',
        eva_safety = ego.eval_value  # 'eva_safety',
        dis_dict = ego.matched_static_path_veh
        save_data = [self.save_time, ego.x, ego.y,ego.phi, ego.u,  ego.v, ego.w,ego.lon_acc,  ego.lat_acc,  ego.w_acc,
            acce_des,  theta_des,  static_path_num,  static_path_index_des,   ego.lane_id,lat_bias_des,lateral_position,
            eva_traffic,  eva_safety,dis_dict[1][0],dis_dict[1][1],dis_dict[2][0],dis_dict[2][1],dis_dict[3][0],dis_dict[3][1]]
        return save_data

def get_nearest_peds(ego_point:list, around_peds:list, desir_dis=20, veh_num=3):

    host_veh_point = np.array(ego_point)
    nearest_peds = [item for item in around_peds if np.linalg.norm(host_veh_point - np.array(
            [item.moving_info.position.point.x, item.moving_info.position.point.y])) < desir_dis]
    nearest_peds = sorted(nearest_peds,key=lambda item: math.sqrt((item.moving_info.position.point.x - host_veh_point[0]) ** 2 +
                                                     (item.moving_info.position.point.y - host_veh_point[1]) ** 2))[:min(len(nearest_peds), veh_num)]
    return nearest_peds

def get_nearest_vehs(ego_point:list, around_vehs:list, desir_dis=50, veh_num=10):

    host_veh_point = np.array(ego_point)
    nearest_vehs = [item for item in around_vehs if np.linalg.norm(host_veh_point - np.array(
            [item['x'], item['y']])) < desir_dis]
    nearest_vehs = sorted(nearest_vehs,key=lambda item: math.sqrt((item['x'] - host_veh_point[0]) ** 2 +
                                                     (item['y'] - host_veh_point[1]) ** 2))[:min(len(nearest_vehs), veh_num)]
    return nearest_vehs

def order_vehicles(ego,vehicles:list):
    if isinstance(vehicles,list):
        dis_list=np.array([abs(item['dis_to_link']-ego.dis_to_link_end) for item in vehicles])
        index = np.argmin(dis_list)
    vehicle=vehicles[index]
    return vehicle

def cul_sd(value_l:list)->float:
    sd=np.std(value_l)

    return sd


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




def world_to_self_car( world_x, world_y, car_x, car_y, car_heading):
    R = [[math.cos(car_heading), math.sin(car_heading), 0],
         [-math.sin(car_heading), math.cos(car_heading), 0], [0, 0, 1]]
    ego_coord_point = np.array(R) @ np.array(
        [[world_x - car_x], [world_y - car_y], [car_heading]]).flatten()

    return ego_coord_point

def checkError(err):
    if err is None:return False
    if err.code != 0:
        print(err.msg)
        return True


def rotation(l, w, phi):
    """phi: rad"""
    diff_x = l * np.cos(phi) - w * np.sin(phi)
    diff_y = l * np.sin(phi) + w * np.cos(phi)
    return (diff_x, diff_y)

def save_csv(key,value_list):
    document_name = './projects/csv' + f'/{key}_{time.strftime("%Y%m%d%H%M%S")}'
    os.makedirs(document_name)
    csv_name=f'{key}_data.csv'
    with open(os.path.join(document_name, csv_name), mode='w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['dis','v_mean','v_std','acc','lat_bias','LC_times',
                         'LC_success_rate','LC_time','LC_deltaV',])  # ['v_a','x_real','acc']
        writer.writerows(value_list)
    csv_name_ = f'{key}_static_data.csv'
    with open(os.path.join(document_name, csv_name_), mode='w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['dis','v_mean','v_std','acc','lat_bias','LC_times',
                         'LC_success_rate','LC_time','LC_deltaV',])  # ['v_a','x_real','acc']
        value_mean=np.mean(value_list,axis=0)
        # value_list_=[[value_mean[0],value_mean[1],np.max(value_list,axis=0)[2],np.min(value_list,axis=0)[3],value_mean[-1]]]
        value_list_=[value_mean]
        writer.writerows(value_list_)

def render(frame:Surr,eval_value,points_d,ego_name: str = None):
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches
    from matplotlib import colors
    # define colors
    cmap = plt.cm.jet
    mycmap = cmap.from_list('Custom cmap',[[0 / 255, 255 / 255, 0 / 255], [255 / 255, 255 / 255, 0 / 255],[255 / 255, 0 / 255, 0 / 255]], cmap.N)
    c_norm = colors.Normalize(vmin=0, vmax=10, clip=True)

    def _draw_rotate_rec(veh, ec, fc: str = 'white'):
        diff_x, diff_y = rotation(-veh['Length'] / 2, -veh['Width'] / 2, veh['phi'])
        rec = patches.Rectangle((veh['x'] + diff_x, veh['y'] + diff_y), veh['Length'], veh['Width'],angle=veh['phi'] / np.pi * 180, ec=ec, fc=fc)
        return rec
    def _draw_circle(point):
        circle = patches.Circle((point[0], point[1]), 0.7, edgecolor='blue', facecolor='none')
        return circle
    fig = plt.figure(figsize=(8, 8))
    ax = plt.subplot()
    x_min, x_max, y_min, y_max = -10000, 10000, -10000, 10000
    rec_handle = _draw_rotate_rec(frame.ego,  'red','white' )
    ax.add_patch(rec_handle)
    for _key, _veh in {**frame.matched_static_path_veh}.items():
        for i in range(2):
            rec_handle = _draw_rotate_rec(_veh[i], 'black' , mycmap(c_norm(3)))
            ax.add_patch(rec_handle)
            ax.text(_veh[i]['x'], _veh[i]['y'], 'id={}, J_value={:.2f}, v={:.1f}'.format(_veh[i]['id'],
                    eval_value['J_value'][_key] ,_veh[i]['u']),va='center',ha='center',rotation=45,fontsize=12)
            ax.scatter(_veh[i]['x'], _veh[i]['y'], c='black', s=5)
            x_min, x_max, y_min, y_max = np.min([x_min, _veh[i]['x']]), np.max([x_max,_veh[i]['x']]), np.min(
                [y_min, _veh[i]['y']]), np.max([y_max, _veh[i]['y']])
            print('id={:<4} x={:<10.2f} y={:<10.2f} v={:<6.2f} phi={:<6.2f} J_value={:<8.2f} eval_safe={:<1.2f} eval_traffic={:<1.2f} l={:<6.1f} w={:<6.1f} dis_to_link={:<6.1f}'.format(
                _veh[i]['id'], _veh[i]['x'],_veh[i]['y'], _veh[i]['u'], _veh[i]['phi'] / np.pi * 180,
                eval_value['J_value'][_key] ,eval_value['val_safe'][_key] ,eval_value['val_traffic'][_key] ,_veh[i]['Length'], _veh[i]['Width'],_veh[i]['dis_to_link']))
    for _key,_point in points_d.items():
        for i in range(2):
            if _key=='0':
                for j in range(len(_point[i])):
                    circle=_draw_circle(_point[i][j])
                    ax.add_patch(circle)
            elif len(_key)==3:
                if i ==0:continue
                for j in range(len(_point[i])):
                    circle = _draw_circle(_point[i][j])
                    ax.add_patch(circle)
            else:
                for j in range(2):
                    circle=_draw_circle(_point[i][j])
                    ax.add_patch(circle)
    plt.axvline(-1.6, c='black')
    plt.axvline(1.6, c='black')

    plt.xlim(x_min - 10, x_max + 10)
    plt.ylim(y_min - 10, y_max + 10)
    plt.axis('equal')

if __name__ == '__main__':
    raw_value,combined_value=[],[]
    raw_data=[]
    single_run=True
    plot_data=True
    key='v_high'
    v_dict={'v_high':20,'v_med':10,'v_low':5}
    # v_dict = { 'v_med': 10, 'v_low': 5}
    latBias_dict = {'latBias_high': 1., 'latBias_med': 0.5, 'latBias_low': 0.}
    nou_dict={'nou_high':1.,'nou_med':0.5,'nou_low':0.1}
    # nou_dict = {  'nou_high':1.}
    density_dict={'density_high':True}

    def cosim_run(path=None,run=True,test_dict=None,ctrl_id='ego'):
        cosim = Cosim()
        static_result={}
        if run:
            cosim.run(test_dict=test_dict)
        if plot_data:
            file_name = cosim.old_file_path.split('/')[-1] if not path else path
            static_result = cosim.load_pkl(file_name, ctrl_id)
        return static_result
    def save_csv_raw(value_list:list):
        keyword=keyword_d[6]+'_ego'


        document_name = './projects/data/paper_conf/abnormal_beha'
        # os.makedirs(document_name)
        folder_path = "./projects/data/paper_conf/abnormal_beha"
        file_extension = ".csv"


        for i,value in enumerate(value_list):
            file_num = len([
                f for f in os.listdir(folder_path)
                if f.endswith(file_extension) and keyword in f])

            csv_name = f'{keyword}_{file_num+1}.csv'

            df = pd.DataFrame(value)
            df.to_csv(os.path.join(document_name, csv_name), index=False,
                      encoding="utf-8")
            print(f"CSV 文件已保存：data_{file_num+1}.csv")


    def save_csv(key,value_list,value_raw=None):
        document_name = './projects/csv' + f'/{key}_{time.strftime("%Y%m%d%H%M%S")}'
        os.makedirs(document_name)
        csv_name=f'{key}_data.csv'
        with open(os.path.join(document_name, csv_name), mode='w', newline='') as file:
            writer = csv.writer(file)
            writer.writerow(['dis','v_mean','v_std','acc','lat_bias','LC_times',
                             'LC_success_rate','LC_time','LC_deltaV',])  # ['v_a','x_real','acc']
            writer.writerows(value_list)
        csv_name_ = f'{key}_static_data.csv'
        with open(os.path.join(document_name, csv_name_), mode='w', newline='') as file:
            writer = csv.writer(file)
            writer.writerow(['dis','v_mean','v_std','acc','lat_bias','LC_times',
                             'LC_success_rate','LC_time','LC_deltaV',])  # ['v_a','x_real','acc']
            value_mean=np.mean(value_list,axis=0)
            # value_list_=[[value_mean[0],value_mean[1],np.max(value_list,axis=0)[2],np.min(value_list,axis=0)[3],value_mean[-1]]]
            value_list_=[value_mean]
            writer.writerows(value_list_)
        if value_raw:
            csv_name_raw = f'{key}_raw_data.csv'
            with open(os.path.join(document_name, csv_name_raw), mode='w', newline='') as file:
                writer = csv.writer(file)
                writer.writerow(['ttc', 'thw', 'lat_bias', 'u_max', 'LC_times', 'vcl_dis'])  # ['v_a','x_real','acc']
                writer.writerows(value_raw)

    if single_run:
        test_dict = dict(nou=1.0) if False else {}
        path = '202504132305-11313-27917'
        static_result=cosim_run(path= None, run= True, test_dict= test_dict, ctrl_id='环境车辆2')#_sg1_lk0_0_10,ego,环境车辆9
        save_csv_raw([static_result])
    else:

        for i in range(5):

            test_dict=dict(density='med')
            path = '202409220945-7048-11555'
            static_result=cosim_run(path=None,run=True,test_dict=test_dict)

            time.sleep(10)

            if True:
                raw_data.append(static_result)
            else:

                combined_value.append(np.array([static_result['vcl_dis_mean'],static_result['u_mean'],static_result['u_stdmean'],
                                               static_result['acc_stdmean'],static_result['lat_bias_mean'],static_result['LC_times_mean'],
                                                static_result['LC_success_rate'],static_result['LC_time_mean'],static_result['LC_deltaV_mean']]).T)
                raw_value.extend(np.array([static_result['ttc'], static_result['thw'],static_result['lat_bias_raw'],static_result['u_max_raw'],
                                         static_result['LCtimes_raw'],static_result['vcl_dis_raw'],static_result['beha_raw']]).T)
                print('dis,v_mean,v_max,v_min,LC_times,lat_bias,beha_times',np.mean(combined_value,axis=0))

        if True:
            save_csv_raw(raw_data)
        else:
            save_csv(key,combined_value,raw_value)

    # else:
    #     for key, value in density_dict.items():
    #         for i in range(30):
    #             test_dict=dict(density=value)
    #             path = '202404052146-5541-8960'
    #             static_result=cosim_run(path=None,run=True,test_dict=test_dict)
    #
    #             combined_value.append(np.array([static_result['vcl_dis_mean'],static_result['u_mean'],static_result['u_max'],
    #                                            static_result['u_min'],static_result['LCtimes_mean'],static_result['lat_bias_mean']]).T)
    #             raw_value.extend(np.array([static_result['ttc'], static_result['thw'],static_result['lat_bias_raw'],static_result['u_max_raw'],
    #                                      static_result['LCtimes_raw'],static_result['vcl_dis_raw']]).T)
    #             print('dis,v_mean,v_max,v_min,LC_times,lat_bias',np.mean(combined_value,axis=0))
    #
    #         save_csv(key,combined_value,raw_value)


    def test_eval_value(Surr):
        import matplotlib.pyplot as plt
        import numpy as np
        ego_dict = dict( Length=4.5, Width=1.8,Weight=1800,max_acc=2.5,max_dec=7)
        Surr = Surr('0',ego_dict)
        path1 = [np.ones(40) * -3.2, np.arange(0, 20, 0.5)]
        path2=[np.zeros(40),np.arange(0.5,20.5,0.5)]
        path3 = [np.ones(40) * 3.2, np.arange(0, 20, 0.5)]
        Surr.matched_static_path_array={1:path1,2:path2,3:path3}
        Surr.lane_id = '2'
        Surr.test=True
        Surr.lane_rad=0.5*math.pi
        # Surr.get_xy_translane()
        for i in [1,2,3]:
            xy=[[-3.2,0],[0,0],[3.2,0]]
            Surr.xy_lane[i]={'x': xy[i-1][0], 'y': xy[i-1][1]}


        ego_simple = dict(id='0', x=0, y=0, u=15, phi=np.pi / 2, Length=4.5, Width=1.8, dis_to_link_end=100)
        ego = dict(id='0',x=0, y=0, u=10, phi=0.7*np.pi / 2,Length=4.5,Width=1.8,dis_to_link_end=100,lane_id='lk2',d=3.2,lane_rad=np.pi / 2,ego=ego_simple)
        def update_ego(**kwargs):
            for key,value in kwargs.items():
                exec('Surr.{0}=value'.format(key),{'Surr':Surr,'value':value})
        update_ego(**ego)
        car1 = dict(id='1',x=-3.2, y=0, u=20, phi=1.0*np.pi / 2,Length=4.5,Width=1.8,lane_id='lk1')
        car1['dis_to_link']=100-car1['y']
        car2 = dict(id='2',x=-3.2, y=-10, u=20, phi=np.pi / 2,Length=4.5,Width=1.8,lane_id='lk1')
        car2['dis_to_link'] = 100 - car2['y']
        car3 = dict(id='3', x=0, y=17, u=00, phi=np.pi / 2,Length=4.5,Width=1.8,lane_id='lk2')
        car3['dis_to_link'] = 100 - car3['y']
        car4 = dict(id='4', x=0, y=-10, u=5, phi=np.pi / 2,Length=4.5,Width=1.8,lane_id='lk2')
        car4['dis_to_link'] = 100 - car4['y']
        car5 = dict(id='5', x=3.2, y=5, u=30, phi=np.pi / 2,Length=4.5,Width=1.8,lane_id='lk3')
        car5['dis_to_link'] = 100 - car5['y']
        car6 = dict(id='6', x=3.2, y=-10, u=15, phi=np.pi / 2,Length=4.5,Width=1.8,lane_id='lk3')
        car6['dis_to_link'] = 100 - car6['y']
        Surr.matched_static_path_veh={1:[car1,car2],2:[car3,car4],3:[car5,car6]}

        c_result = Surr.check_collide()
        Surr.safe_dis = safe_dis = c_result[0]
        points_d = c_result[1]
        Surr.safe_dis_nb = c_result[2]
        print('==危险==') if safe_dis <= 0.1 else print('==安全==')

        eval_value = Surr.eval_function()
        def number_test():
            Surr.target_v=16.
            eval_value_test={'safe':[],'traffic':[],'acc':[],'acc_raw':[],'safe_dis':[],'steer_raw':[]}
            eval_value_list=[]
            eval_value=[]
            v_list=[1.*(i+1.) for i in range(20)]
            d_list = [2. * (i + 1.)+4.5 for i in range(25)]
            ii=0
            for i_ in v_list:
                for j_ in d_list:
                    ii+=1
                    # car3_=copy.deepcopy(car3)
                    car3_=car3
                    car3_['y']=j_+ego['y']
                    car3_['dis_to_link'] = 100 - car3_['y']
                    car3_['u']=i_
                    safe_value=Surr.safe_evaluation(2,[car3_,car4])
                    traffic_value=Surr.traffic_evaluation([car3_,car4])
                    eval_value_test['safe'].append(safe_value)
                    eval_value_test['traffic'].append(traffic_value)

                    c_result=Surr.check_collide()
                    Surr.safe_dis=c_result[0]
                    Surr.safe_dis_nb=c_result[2]
                    Surr.eval_function()

                    Surr.selected_path_id=1

                    ref_path = Surr.matched_static_path_array[Surr.selected_path_id]
                    new_ref_path = Surr.gen_new_static_path(ref_path, target_v=Surr.target_v, target_phi=Surr.lane_rad,
                                                            y_bias=Surr.y_bias)
                    ctrl_value = Surr.ccbf_controler(new_ref_path)
                    # c_result = Surr.check_collide()
                    # safe_dis = c_result[0]
                    eval_value_test['acc'].append(ctrl_value[0])
                    eval_value_test['acc_raw'].append(Surr.accel_raw)
                    eval_value_test['safe_dis'].append(Surr.safe_dis)
                    eval_value_test['steer_raw'].append(Surr.steer_raw)

                    if ii==1:
                        title=['ego_u', 'leader_u', 'leader_dis', 'safe', 'traffic', 'acc', 'acc_raw', 'safe_dis','steer_raw']
                        eval_value_list.append(title)
                    eval_value = [ego['u'],i_, j_-4.5,safe_value,  traffic_value,  ctrl_value[0],  Surr.accel_raw,  Surr.safe_dis]
                    eval_value_list.append(eval_value)

                    csv_a=False
                    if csv_a:
                        with open('test.csv',mode='a',newline='') as f:
                            writer = csv.writer(f)
                            if ii==1:writer.writerow(['ego_u','leader_u','leader_dis','safe','traffic','acc','acc_raw','safe_dis','steer_raw'])
                            writer.writerow([ego['u'],i_, j_-4.5, safe_value, traffic_value,ctrl_value[0],Surr.accel_raw,Surr.safe_dis,Surr.steer_raw])

            with open('test.csv', mode='w', newline='') as f:
                writer = csv.writer(f)
                # if ii == 1: writer.writerow(
                #     ['ego_u', 'leader_u', 'leader_dis', 'safe', 'traffic', 'acc', 'acc_raw', 'safe_dis'])
                for row in eval_value_list:
                    writer.writerow(row)


            d_list_=[(i+1)*2 for i in range(25)]
            # plt.plot(d_list_,eval_value_test['safe'][:25],label='Safe eval')
            # plt.plot(d_list_,eval_value_test['traffic'][:25],label='Traffic eval')
            plt.plot(d_list_, eval_value_test['acc'][:25], label='Acc eval')
            plt.plot(d_list_, eval_value_test['acc_raw'][:25], label='Acc_raw eval')
            plt.plot(d_list_, eval_value_test['safe_dis'][:25], label='Safe_dis eval')
            plt.plot(d_list_, eval_value_test['steer_raw'][:25], label='Steer_raw eval')
            plt.xlabel('Leader dis')
            plt.ylabel('Eval value')
            plt.legend()
        # number_test()



        ref_path=Surr.matched_static_path_array[Surr.selected_path_id]
        new_ref_path = Surr.gen_new_static_path(ref_path, target_v=Surr.target_v, target_phi=Surr.lane_rad, y_bias=Surr.y_bias)
        ctrl_value=Surr.ccbf_controler(new_ref_path)
        print('控制量为：',ctrl_value)

        render(Surr,eval_value,points_d)
        plt.show()


    def num_test_plot():
        import pandas as pd
        import matplotlib.pyplot as plt
        plt.rcParams['font.sans-serif'] = ['SimHei']  # 指定默认字体
        plt.rcParams['axes.unicode_minus'] = False  # 解决保存图像是负号'-'显示为方块的问题
        data = pd.read_csv('test.csv')
        # print(data.head())
        data_=np.array(data.T)
        data_safe=data_[3]
        data_traffic=data_[4]
        data_acc = data_[5]
        data_acc_raw = data_[6]
        data_safe_dis = data_[7]
        data_steer_raw = data_[8]

        d_list_ = [(i + 1) * 2 for i in range(25)]
        def plot_item(value):
            for i in range(3):
                plt.plot(d_list_,value[25*2*i:25*(2*i+1)],label=f'前车速度为{2*(i+1)} m/s')

        plot_item(data_steer_raw)
        plt.xlabel('前车距离 [m/s]')
        plt.ylabel('方向盘转角')#安全距离，加速度，原加速度，通行效率，安全值，方向盘转角
        plt.legend()
        plt.savefig('steer_raw.png')#traffic,acc,acc_raw,safe,safe_dis,steer_raw
        plt.show()






    def check_csv():
        import csv
        document_name = './projects/pkl/202310041302-4531-3714'
        with open(os.path.join(document_name,'bias.csv'), 'r') as infile, open(os.path.join(document_name,'bias1.csv'), 'w', newline='') as outfile:
            reader = csv.reader(infile)
            writer = csv.writer(outfile)
            for row in reader:
                if any(row):
                    writer.writerow(row)
    def concat_csv():
        import os
        import glob
        import pandas as pd

        # 指定包含CSV文件的文件夹路径
        folder_path = './projects/pkl'  # 请将'path_to_folder'替换为实际的文件夹路径

        # 获取文件夹中所有CSV文件的路径
        csv_files = glob.glob(os.path.join(folder_path, '**', 'bias.csv'), recursive=True)

        # 创建一个空的DataFrame用于存储合并后的数据
        merged_data = pd.DataFrame()

        # 遍历CSV文件并合并数据
        for file in csv_files:
            # 读取CSV文件
            data = pd.read_csv(file,header=None)
            # 检查数据是否为空，如果不是空行，则将其添加到合并的DataFrame中
            if not data.empty:
                merged_data = pd.concat([merged_data, data])

                # 将合并后的数据写入新的CSV文件
        # os.makedirs(folder_path+'/merged_csv/')
        merged_data.to_csv(os.path.join(folder_path+'/merged_csv/','merged_data1.csv'), index=False)
    def plot_csv():
        import pandas as pd
        import matplotlib.pyplot as plt
        folder_path = './projects/pkl/merged_csv/merged_data0.csv'
        folder_path1 = './projects/pkl/merged_csv/y_data.csv'
        data = pd.read_csv(folder_path)
        data1 = pd.read_csv(folder_path1)
        print(data.head())
        print(data1.head())
        values = data['bias_y']
        values1 = np.array(data1['y'])-np.mean(data1['y'])
        # values1 = np.array(data1['y']) - np.mean(data1['y'])
        plt.rcParams['font.sans-serif'] = ['SimHei']  # 指定默认字体
        plt.rcParams['axes.unicode_minus'] = False  # 解决保存图像是负号'-'显示为方块的问题
        fig=plt.figure(figsize=(8,6))
        plt.hist(list(values), bins=50,range=(-1,1), edgecolor='black',color='blue', alpha=0.5,label='仿真模型')  # 20个bin（条形）
        plt.hist(values1[:len(values)], bins=50, range=(-1,1),edgecolor='black',color='red', alpha=0.5,label='high_D数据集')  # 20个bin（条形）
        # plt.title('Histogram')
        # plt.xlabel('v_bias [m/s]')
        plt.xlabel('y_bias [m]')
        plt.ylabel('Frequency')
        plt.legend()
        plt.grid(True)
        plt.show()
    # plot_csv()
    # concat_csv()
    # check_csv()
    # test_eval_value(Surr)
    # num_test_plot()
