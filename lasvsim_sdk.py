import os
import random
# from lasvsim_openapi.client import Client
# from lasvsim_openapi.http_client import HttpConfig
# from lasvsim_openapi.simulator import SimulatorConfig
import time
import json
import numpy as np

from lasvsim_openapi.client import Client,SimulatorConfig
from lasvsim_openapi.http_client import HttpConfig
# from lasvsim_openapi.simulator import SimulatorConfig  #260326 注释
from lasvsim_openapi.simulator_model import SimulatorConfig #260326 新加

from lasvsim_openapi.simulator_model import StepCode, Obstacle, ObjBaseInfo, ObjMovingInfo, Position, Point, LocalMap, LaneBoundary, LineString
from lasvsim_openapi.sim_record import SimRecord
from newV2 import Surr
import time
import api_tools

#正常仿真时，这个初始设置关掉
# init_set={
#     'latBias':0,'v':15,'mobil_enabled':True,'abnormal_on':True,'nou':0.9
# }
init_set={}

# 接口地址
# endpoint = os.getenv("QX_ENDPOINT")  # 线上环境地址: https://qianxing-api.risenlighten.com
# endpoint = 'https://qianxing-api.risenlighten.com'
def env_init():
    product_env = "http://localhost:8008"
    # product_env = "https://qianxing-api.risenlighten.com"

    endpoint = product_env  #260326注释

    # endpoint = os.getenv(
    #     "QX_ENDPOINT"
    # )  # 线上环境地址: https://qianxing-api.risenlighten.com
    # 授权token
    # token = os.getenv("QX_TOKEN")  # 登录仿真平台后访问https://qianxing.risenlighten.com/#/usecenter/personalCenter, 点击最下面按钮复制token
    token = ('eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.ey'
             'J1aWQiOjEzLCJvaWQiOjEwMSwibmFtZSI6IueGiuads'
             'CIsImlkZW50aXR5Ijoibm9ybWFsIiwicGVybWlzc2lv'
             'bnMiOltdLCJpc3MiOiJ1c2VyIiwic3ViIjoiTGFzVlN'
             'pbSIsImV4cCI6MTc4MTI3NzAzOCwibmJmIjoxNzc4Nj'
             'g1MDM4LCJpYXQiOjE3Nzg2ODUwMzgsImp0aSI6IjEzI'
             'n0.Im0cCjOO0E4ipBL6W0ZWwKRI0cmH9TqMXNK__xSJJ5E')
    # 登录仿真平台, 选择想要进行联合仿真的任务及剧本
    task_id = 15496  # 替换为你的任务ID
    record_id = 71648  # 替换为你的剧本ID
    #稀疏弯道：11962,34089,
    #拥堵弯道： 12513,38278
    #拥堵直道：12819,39759
    #拥堵交叉口：10139,21907

    #清华周边A:15456,71047；B:15496,71648;C:15504,71699;D:15517,72045
    #亦庄1：15457,71053;B:15500,71679;C:15533,72375;D:15535,72408

    #【自驾测试】多车道场景（15266，67309），交叉口场景（15283，67700）(15318,68553)

    # 1. 初始化客户端
    cli = Client(HttpConfig(
        endpoint=endpoint,  # 接口地址
        token=token,  # 授权token
    ))

    # 2. 拷贝剧本, 返回的结构中new_record_id字段就是新创建的剧本ID
    # 仿真结束后可到该剧本下查看结果详情
    new_record = cli.process_task.copy_record(task_id, record_id)
    print("拷贝剧本成功")

    # 3. 通过拷贝的场景Id、Version和SimRecordId初始化仿真器
    simulator = cli.init_simulator_from_config(
        SimulatorConfig(
            scen_id=new_record.scen_id,
            scen_ver=new_record.scen_ver,
            sim_record_id=new_record.sim_record_id,
        )
    )
    print("初始化仿真器成功")
    return simulator,new_record,task_id
def run(track_id,test_info,ctrl_num,vehicle_id):
    test_veh=vehicle_id#测试车辆1、ego
    simulator,new_record,task_id=env_init()
    # task_record = client.process_task.copy_record(task_id=task_id, record_id=record_id)
    # sim_config = SimulatorConfig(scen_id=task_record.scen_id, scen_ver=task_record.scen_ver,
    #                              sim_record_id=task_record.sim_record_id)
    # simulator = client.init_simulator_from_config(sim_config=sim_config)

    try:
        # 获取测试车辆列表
        test_vehicle_list = simulator.get_test_vehicle_id_list()
        print("测试车辆ID列表:", test_vehicle_list)
        # ctrl_num=1

        cosim = api_tools.cosim(vehicle_id=test_veh)
        cosim.abnormal_work=init_set['abnormal_on'] if "abnormal_on" in init_set else False
        if test_info["TEST_MODE"]=="qianxing_model":cosim.abnormal_work=False
        if init_set and init_set['abnormal_on'] and init_set['mobil_enabled']:
            cosim.run_qifa=True

        # 记录仿真器运行状态(True: 运行中; False: 运行结束), 任务运行过程中持续更新该状态

        for i in range(1600):
            # step_res = simulator.step()
            # print(f"第 {i} 步结果: {step_res}")
            #
            # is_running = step_res.code.is_running()
            # print("step", i)

            # 使测试车辆环形行驶

            start_time = time.time()
            # 要控制的其他周车列表
            all=api_tools.getallvehicle(simulator)
            all_pos=cosim.allvehs_info=api_tools.get_allvehs_position(simulator,test_vehicle_list.list[0])
            static_paths = api_tools.get_ref_paths(simulator, test_veh)
            # AV_ctl_val = api_tools.api_tools.get_veh_ctlVal(simulator, test_veh)
            # veh_percep_info = api_tools.getPercepinfo(simulator, test_veh) if test_info["AV_TEST"] else []
            cosim.update(static_paths,all_pos)
            # ctrl_veh_ids=api_tools.get_ctrl_vehs('ego',all_pos,3)
            # 遍历要控制的车辆列表，实例化每一辆车，通过接口获得每辆车的状态信息、静态路径信息、环境周车信息、导航路径信息。

            if not cosim.vehicle_id_list_new:
                cosim.vehicle_id_list_new=ctrl_veh_ids = api_tools.get_ctrl_vehs(test_veh, all_pos, ctrl_num)#测试车辆1,ego
                # if True:
                #     leader_id='npc3'
                #     cosim.vehicle_id_list_new.append(leader_id)
                # cosim.key_ab_veh_id  =cosim.leader_id= cosim.get_leader(cosim.vehicle_id_list_new)

                for veh in ctrl_veh_ids:
                    veh_info = api_tools.get_veh_dict(simulator,veh)
                    cosim.ctrl_vehs.append(Surr(veh, veh_info, init_set))

            # 对每一辆车路径进行评估，得到最优路径
            if i%200==0:
                QF_TIME=50 +i
            else:QF_TIME=50
            ADD_TIME=60
            if cosim.abnormal_work and not cosim.abnormal_veh_dict and not cosim.run_qifa:
                abnormal_veh_dict = cosim.ctrl_abnormal_veh(all_pos)
                try:
                    veh_id = list(abnormal_veh_dict.keys())[0]
                    if veh_id not in [veh.id for veh in cosim.ctrl_vehs]:
                        veh_info = api_tools.get_veh_dict(simulator,veh_id)

                        cosim.ctrl_vehs.append(Surr(veh_id, veh_info, init_set))
                        print('添加车辆id:', veh_id)
                        cosim.vehicle_id_list_new.append(veh_id)
                except:
                    ...
            if cosim.run_qifa and i==QF_TIME:
                cosim.key_ab_veh_id = cosim.leader_id = cosim.get_leader(cosim.vehicle_id_list_new)

                if cosim.key_ab_veh_id not in [veh.id for veh in cosim.ctrl_vehs]:
                    veh_info = api_tools.get_veh_dict(simulator,cosim.key_ab_veh_id)

                    cosim.ctrl_vehs.append(Surr(cosim.key_ab_veh_id, veh_info, init_set))
                    # ctrl_vehs.append(veh_info)
                    print('添加启发车辆id:', cosim.key_ab_veh_id)
                    if cosim.key_ab_veh_id not in cosim.vehicle_id_list_new:
                        cosim.vehicle_id_list_new.append(cosim.key_ab_veh_id)

            ii = 0
            ego_veh=cosim.ctrl_vehs[0]
            for veh in cosim.ctrl_vehs:
                start_time1=time.time()
                ii += 1
                print('='*100)
                print(f"控制第{ii}辆车，id:{veh.id},总计{len(cosim.ctrl_vehs)}辆车")
                if cosim.abnormal_work and not cosim.run_qifa: cosim.abnormal_beha_info(veh, abnormal_veh_dict)  # 异常行为处理
                veh_info = api_tools.get_veh_info(simulator, veh.id)
                static_paths = api_tools.get_ref_paths(simulator, veh.id)
                veh_nav_info = api_tools.getNavinfo(simulator, veh.id).navigation_info
                destination = veh_nav_info.destination
                veh_nav_list = veh_nav_info.link_nav
                nav_res = simulator.get_idc_vehicle_nav(veh.id)
                veh_mov_id=nav_res.next_movement_id
                dis_to_next_junction=nav_res.dis_to_next_junction
                next_junction=nav_res.next_junction_id
                try:
                    move_list=simulator.get_movement_list(next_junction).list
                    direction = [item for item in move_list if item.movement_id == veh_mov_id][0].flow_direction
                except:
                    move_list=[]
                    direction=''
                nav_info=(veh_nav_list,direction)
                print(f'next_junction:{next_junction},move_list长度:{len(move_list)},direction:{direction}')


                # peds = simulator.get_ped_id_list().list
                # peds_info = simulator.get_ped_base_info(peds[:10])
                try:
                    if veh_mov_id==None:light_status=[]
                    else:
                        light_status=simulator.get_movement_signal(veh_mov_id)
                except:
                    light_status=[]

                if "cof" in test_info:
                    cof=test_info['cof']
                else:cof=[1,1,1,1]
                start_time2 = time.time()
                is_ego_leader = veh.id == cosim.leader_id
                #=========================
                case_info={'test_veh_id':test_veh,'i_beha':[0],'is_ego_leader':is_ego_leader,'v_leader':8,'v_ego':8}
                #=========================
                # if len(static_paths.reference_lines)==0:
                #     # continue
                #     cosim.ctrl_vehs=[item for item in cosim.ctrl_vehs if item !=veh]#
                if test_info["TEST_MODE"]=="qianxing_model": #所有车辆都由千行模型控制
                    veh.update(cosim.peds_info, veh_info, all_pos,all,light_status,dis_to_next_junction, static_paths, nav_info, cof,
                               i_beha=cosim.i_beha, case_info=case_info, AV_TEST=True,ego_veh=ego_veh)
                    ctl_value=api_tools.get_veh_ctlVal(simulator,veh.id)
                    res_value = {"control_value": [ctl_value[0], ctl_value[1]]}
                else:

                    if  test_info["AV_TEST"] and veh.id==cosim.vehicle_id:
                        veh.update(cosim.peds_info, veh_info, all_pos,all,light_status,dis_to_next_junction, static_paths, nav_info, cof,
                                   i_beha=cosim.i_beha, case_info=case_info,AV_TEST=True)
                        res_value = {"control_value":[cosim.ego_acc, 0.0]}
                        print('当前位置：', cosim.ego_lane_idx)
                    else:
                        # try:
                            res_value = veh.update(cosim.peds_info, veh_info, all_pos,all, light_status,dis_to_next_junction,static_paths, nav_info, cof,
                                           i_beha=cosim.i_beha, case_info=case_info,ego_veh=ego_veh)
                            print("采用模型控制量：",res_value['control_value'])
                        # except:
                        #     continue
                end_time2 = time.time()
                step_time2=end_time2-start_time2
                print('===单步时间为：', step_time2, 's')
                print('ctrl_value:',res_value['control_value'])

                if test_info["TEST_MODE"]!="qianxing_model" and  veh.id != cosim.vehicle_id and cosim.abnormal_work and not cosim.run_qifa and res_value['abnormal_status']['i_beha']!=0:
                    cosim.check_done(res_value,veh,abnormal_veh_dict)

                if cosim.run_qifa and veh.id == cosim.key_ab_veh_id:  # veh.i_beha!=0 ,veh.id==self.ab_veh
                    if len(cosim.beha_list)==0:
                        cosim.beha_list=cosim.sampler_beha_for_qifa()
                    if len(cosim.beha_list)>0 and not cosim.qifa_trigged:veh.i_beha=random.choice(cosim.beha_list)
                    print('启发异常行为',cosim.beha_list,"异常车辆：",cosim.key_ab_veh_id)

                    if cosim.trigger_qifa(veh.i_beha):
                        cosim.qifa_trigged=True

                    if cosim.qifa_trigged:
                        ctrl_value = cosim.action_qifa( veh, static_paths)
                        if cosim.qifa_done: veh.beha_num += 1
                        simulator.set_vehicle_control_info(veh.id, ste_wheel=ctrl_value[1],lon_acc=ctrl_value[0])
                    else:
                        simulator.set_vehicle_control_info(veh.id, ste_wheel=res_value['control_value'][1], lon_acc=res_value['control_value'][0])
                    if i == QF_TIME + ADD_TIME: cosim.key_ab_veh_id = ''
                else:
                    if test_mode=="qianxing_model":
                        ...
                    else:
                        if veh.id == cosim.vehicle_id:
                            #如果是测试车，就跳过不控制
                            simulator.set_vehicle_control_info(veh.id, ste_wheel=res_value['control_value'][1],
                                                           lon_acc=res_value['control_value'][0])
                        else:
                            simulator.set_vehicle_control_info(veh.id, ste_wheel=res_value['control_value'][1], lon_acc=res_value['control_value'][0])

                veh_dict={"id":veh.id,"ref_x":veh.ref_x,"ref_y":veh.ref_y,"sel_idx":veh.selected_path_id,"bias":veh.bias_lat,"track_id":str(track_id)+"-"+str(ii),
                          "ttc":veh.TTC ,"thw":veh.THW,"vcl_dis":veh.vcl_real_dis,"vcl_u":veh.vcl_u,
                          "i_beha":veh.i_beha,"ab_times":veh.beha_num,"jerk":veh.acc_lon-veh.pre_acc if veh.id!=cosim.vehicle_id else cosim.ego_jerk,
                          "w":veh.phi-veh.phi_last,"step_tag":veh.step_tag,
                          "kde":cosim.kde if veh.id==cosim.vehicle_id else -1,
                          "AV_U":cosim.ego_info[cosim.vehicle_id][1].u,
                          "AV_acc":cosim.ego_info[cosim.vehicle_id][1].u_acc,
                          "AV_steer":cosim.ego_info[cosim.vehicle_id][1].heading,"AV_Lane_idx":cosim.ego_lane_idx,
                          }
                cosim.save_veh_info(veh_info,res_value['control_value'] ,veh_dict,i)

                # 执行仿真器步骤
                end_time = time.time()
                step_time = end_time - start_time1

                print('单步时间为：', step_time, 's')

            # cosim.cal_veh_key_values(ego_veh)
            # step一步
            step_res = simulator.step()
            print(f"第 {i} 步结果: {step_res}")

            is_running = step_res.code.is_running()
            print("step", i)

            if step_res.message in ["已结束","未通过" ] :
                print("="*50,"\n",step_res.message)
                print("is_running:",is_running)
                break

        #连续保存多条轨迹
        # cosim.save_traj_info_tocsv(track_id)
            # 可在此处继续调用其他接口, 查看联合仿真文档: https://www.risenlighten.com/#/union
        task_id=str(task_id)
        cosim.save_data_plot(task_id=task_id)
        # 仿真结束后, 到千行仿真平台对应的taskId/recordId下查看联合仿真结果详情
        print(f"https://qianxing.risenlighten.com/#/configuration/circleTask?id={task_id}")

        # 如想直接查看本次联合仿真的回放视频, 可访问下面网址：
        print(
            f"https://qianxing.risenlighten.com/#/sampleRoad/cartest/?id={task_id}&record_id={new_record.new_record_id}&sim_record_id={new_record.sim_record_id}")
        # 停止仿真器, 释放服务器资源
        cosim.ctrl_vehs.clear()
    finally:
        simulator.stop()





if __name__ == "__main__":
    # test_type='one_test'#normal_vs,ablation_vs,robust_vs,abnormal_vs
    vehicle_id = '测试车辆1'
    test_type='normal_vs'
    test_mode='NA-Driver_model' #qianxing_model,IDM_MOBIL_model,NA-Driver_model
    test_num=1 #测试次数
    ctrl_num=1
    cof_array=[[1,1,1,1],[1,0,1,1],[0,1,1,1],[1,1,0,1],[1,1,1,0]]

    #===============常规行为对比实验======================
    test_info = {'AV_TEST':False,"TEST_MODE":test_mode}
    if test_type=='normal_vs':
        for i in range(test_num):
            print(f"第{i}次仿真开始")
            run(i,test_info,ctrl_num,vehicle_id)
    #===========消融实验====================
    if test_type == 'ablation_vs':
        for i in range(4):
            print(f"第{i}组参数仿真开始")
            ii=i+1
            cof=cof_array[ii]
            test_info={'cof':cof}
            for j in range(2):
                print(f"第{i*10+j}次仿真开始")
                run(ii*10+j,test_info,ctrl_num,vehicle_id)

    #============鲁棒性测试===================
    if test_type == 'robust_vs':
        cof = np.array(cof_array[0])
        for i in range(10):
            disturb = abs(np.random.normal(0, 1,4))
            new_cof = cof - 0.1 * disturb
            test_info = {'cof': new_cof}
            run(i,test_info,ctrl_num,vehicle_id)


    # ==========异常行为对比测试================
    test_info = {'AV_TEST': True,"TEST_MODE":test_mode}
    if test_type == 'abnormal_vs':
        for i in range(test_num):
            print(f"第{i}次仿真开始")
            run(i, test_info,ctrl_num,vehicle_id)



    # ==========成功失败案例测试================
    if test_type == 'success_rate_vs':
        for i in range(test_num):
            print(f"第{i}次仿真开始")
            run(i, {},ctrl_num,vehicle_id)




