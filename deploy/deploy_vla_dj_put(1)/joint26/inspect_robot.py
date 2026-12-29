#!/usr/bin/env python3
"""Read ROS graph, named feedback joints and controller claims without motion commands."""
import argparse
from datetime import datetime, timezone
import json
import importlib.util
import hashlib
import math
import os
from pathlib import Path
import time
import sys
import xml.etree.ElementTree as ET

from contract import CONTRACT, JOINT_NAMES


def teleop_config_record(path):
    source = Path(path).expanduser()
    result = {'path':str(source),'exists':source.is_file(),'used_for_initialization':False}
    if not result['exists']:
        result['error'] = 'Configuration is not present on this machine; collect it from the robot computer.'
        return result
    try:
        if source.stat().st_size > 2*1024*1024:
            raise ValueError('Configuration exceeds the 2MiB inspection limit')
        raw = source.read_bytes()
        result.update(sha256=hashlib.sha256(raw).hexdigest(),content_yaml=raw.decode('utf-8'))
    except (OSError,ValueError) as error:
        result['error'] = str(error)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ros-domain-id', type=int)
    parser.add_argument('--site', type=Path, default=Path(__file__).with_name('site.json'))
    parser.add_argument('--teleop-params', type=Path, help='Actual WBC initial-pose/control YAML; default is the path configured in site.json')
    parser.add_argument('--seconds', type=float, default=5)
    parser.add_argument('--output', type=Path, default=Path('robot_site_report.json'))
    args = parser.parse_args()
    site = json.loads(args.site.read_text())
    teleop = teleop_config_record(args.teleop_params or site['teleop_params_path'])
    if args.ros_domain_id is not None:
        os.environ['ROS_DOMAIN_ID'] = str(args.ros_domain_id)
    else:
        os.environ.setdefault('ROS_DOMAIN_ID',str(site['ros_domain_id']))
    try:
        import rclpy
        from rclpy.node import Node
        from rclpy.qos import qos_profile_sensor_data, QoSProfile, DurabilityPolicy
        from sensor_msgs.msg import JointState
        from std_msgs.msg import String
    except (ImportError, OSError) as error:
        result = {'checked_at_utc':datetime.now(timezone.utc).isoformat(),'ros_available':False,
                  'python':sys.executable,'python_version':sys.version,'error':str(error),
                  'sdk_packages':{name:bool(importlib.util.find_spec(name)) for name in ['rokae','linkerbot']},
                  'teleop_params':teleop,
                  'inference_only':True,'note':'Run in the existing robot ROS/Python environment; no SDK initialization or motion has been attempted.'}
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
        print('ROS_ENVIRONMENT_UNAVAILABLE; diagnostic report saved:',args.output)
        return
    rclpy.init()
    node = Node('vla_joint26_interface_inspection_readonly')
    result = {'checked_at_utc':datetime.now(timezone.utc).isoformat(), 'ros_domain_id':os.environ.get('ROS_DOMAIN_ID','0'),
              'inference_only':True, 'ros_available':True,'python':sys.executable,
              'expected_joint_names':JOINT_NAMES, 'joint_states':None,
              'controllers':[], 'robot_description_limits':{},'ros2_control_joints':{}, 'topics':[], 'notes':[]}
    result['teleop_params'] = teleop
    def joints(message):
        result['joint_states'] = {'names':list(message.name),
            'position':[float(v) if math.isfinite(v) else None for v in message.position],
            'stamp_sec':message.header.stamp.sec, 'stamp_nanosec':message.header.stamp.nanosec}
    def description(message):
        try:
            robot = ET.fromstring(message.data)
            for joint in robot.findall('joint'):
                name = joint.attrib.get('name')
                if name not in JOINT_NAMES:
                    continue
                limit = joint.find('limit')
                result['robot_description_limits'][name] = {'type':joint.attrib.get('type'), 'limits':dict(limit.attrib) if limit is not None else {}}
            for system in robot.findall('ros2_control'):
                for joint in system.findall('joint'):
                    name = joint.attrib.get('name')
                    if name not in JOINT_NAMES:
                        continue
                    result['ros2_control_joints'][name] = {'system':system.attrib.get('name'),
                        'hardware_plugin':system.findtext('hardware/plugin'),
                        'command_interfaces':[v.attrib.get('name') for v in joint.findall('command_interface')],
                        'state_interfaces':[v.attrib.get('name') for v in joint.findall('state_interface')]}
        except ET.ParseError as error:
            result['notes'].append('URDF parse failed: '+str(error))
    subscriptions = [node.create_subscription(JointState, site['joint_state_topic'], joints, qos_profile_sensor_data)]
    deadline = time.monotonic()+max(1,args.seconds)
    while time.monotonic() < deadline:
        rclpy.spin_once(node, timeout_sec=.1)
    topics = node.get_topic_names_and_types()
    qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    for topic,types in topics:
        if topic.endswith('robot_description') and 'std_msgs/msg/String' in types:
            subscriptions.append(node.create_subscription(String, topic, description, qos))
        if any(word in topic for word in ['image','joint','hand','arm','controller','trajectory','vla']):
            pubs = node.get_publishers_info_by_topic(topic)
            subs = node.get_subscriptions_info_by_topic(topic)
            result['topics'].append({'name':topic,'types':types,
                'publishers':[{'node':v.node_name,'namespace':v.node_namespace} for v in pubs],
                'subscribers':[{'node':v.node_name,'namespace':v.node_namespace} for v in subs]})
    try:
        from controller_manager_msgs.srv import ListControllers
        for service,types in node.get_service_names_and_types():
            if 'controller_manager_msgs/srv/ListControllers' not in types:
                continue
            client = node.create_client(ListControllers, service)
            if not client.wait_for_service(timeout_sec=1):
                continue
            future = client.call_async(ListControllers.Request())
            rclpy.spin_until_future_complete(node, future, timeout_sec=3)
            if future.done() and future.result():
                for controller in future.result().controller:
                    result['controllers'].append({'service':service,'name':controller.name,'type':controller.type,
                        'state':controller.state,'claimed_interfaces':list(controller.claimed_interfaces)})
    except ImportError:
        result['notes'].append('controller_manager_msgs unavailable; controller service inspection skipped')
    except Exception as error:
        result['notes'].append('Controller service inspection failed: '+str(error))
    until = time.monotonic()+1
    while time.monotonic() < until:
        rclpy.spin_once(node, timeout_sec=.1)
    observed = set((result['joint_states'] or {}).get('names',[]))
    result['missing_expected_joints'] = [name for name in JOINT_NAMES if name not in observed]
    result['notes'].append('A recorded action topic or a ROS subscriber alone does not establish a calibrated motor control interface.')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    print('SITE_REPORT',args.output)
    print('MISSING_JOINTS',result['missing_expected_joints'])
    print('CONTROLLERS',[(c['name'],c['state']) for c in result['controllers']])
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
