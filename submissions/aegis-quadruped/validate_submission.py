#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Aegis四足机器人 - 提交验证脚本
验证所有必要文件和格式是否正确
"""
import os
import sys
import json
import subprocess
from pathlib import Path


class SubmissionValidator:
    """提交验证器"""
    
    def __init__(self, submission_dir=None):
        if submission_dir is None:
            submission_dir = Path(__file__).parent
        self.submission_dir = Path(submission_dir)
        self.errors = []
        self.warnings = []
        self.checks_passed = 0
        self.checks_total = 0
    
    def check(self, condition, message, is_error=True):
        """执行检查"""
        self.checks_total += 1
        if condition:
            self.checks_passed += 1
            print(f"  ✅ {message}")
        else:
            if is_error:
                self.errors.append(message)
                print(f"  ❌ {message}")
            else:
                self.warnings.append(message)
                print(f"  ⚠️  {message}")
    
    def validate_registration(self):
        """验证registration.json"""
        print("\n📋 验证 registration.json")
        reg_path = self.submission_dir / "registration.json"
        
        self.check(reg_path.exists(), "registration.json 存在")
        
        if reg_path.exists():
            with open(reg_path) as f:
                reg = json.load(f)
            
            self.check("uuid" in reg, "包含 uuid 字段")
            self.check("participant_name" in reg, "包含 participant_name 字段")
            self.check("project_name" in reg, "包含 project_name 字段")
            
            if "uuid" in reg:
                uuid = reg["uuid"]
                self.check(len(uuid) == 36, f"UUID格式正确 ({uuid[:8]}...)")
    
    def validate_core_files(self):
        """验证核心文件"""
        print("\n📁 验证核心文件")
        
        required_files = [
            "aegis_zmp.py",
            "aegis_course.xml",
            "config.json",
            "README.md",
            "requirements.txt",
        ]
        
        for filename in required_files:
            filepath = self.submission_dir / filename
            self.check(filepath.exists(), f"{filename} 存在")
    
    def validate_video(self):
        """验证视频文件"""
        print("\n🎬 验证 demo.mp4")
        video_path = self.submission_dir / "demo.mp4"
        
        self.check(video_path.exists(), "demo.mp4 存在")
        
        if video_path.exists():
            size_mb = video_path.stat().st_size / (1024 * 1024)
            self.check(size_mb > 0.5, f"视频大小: {size_mb:.1f}MB (>0.5MB)", is_error=False)
            
            # 检查视频格式
            try:
                result = subprocess.run(
                    ["ffprobe", "-v", "quiet", "-print_format", "json", 
                     "-show_format", str(video_path)],
                    capture_output=True, text=True, timeout=10
                )
                if result.returncode == 0:
                    info = json.loads(result.stdout)
                    duration = float(info.get("format", {}).get("duration", 0))
                    self.check(duration > 10, f"视频时长: {duration:.1f}s (>10s)", is_error=False)
                else:
                    self.check(False, "无法读取视频信息", is_error=False)
            except:
                self.check(False, "ffprobe未安装，跳过视频检查", is_error=False)
    
    def validate_artifacts(self):
        """验证artifacts目录"""
        print("\n📦 验证 artifacts/")
        artifacts_dir = self.submission_dir / "artifacts"
        
        self.check(artifacts_dir.exists(), "artifacts/ 目录存在")
        
        if artifacts_dir.exists():
            required_artifacts = [
                "trajectory.json",
                "evaluation.json",
                "contact_timeline.json",
            ]
            
            for filename in required_artifacts:
                filepath = artifacts_dir / filename
                self.check(filepath.exists(), f"artifacts/{filename} 存在")
                
                if filepath.exists():
                    try:
                        with open(filepath) as f:
                            data = json.load(f)
                        self.check(True, f"artifacts/{filename} JSON格式正确")
                    except json.JSONDecodeError as e:
                        self.check(False, f"artifacts/{filename} JSON解析失败: {e}")
    
    def validate_tests(self):
        """验证测试文件"""
        print("\n🧪 验证测试文件")
        
        test_files = [
            "test_aegis_v2.py",
            "test_complete.py",
        ]
        
        test_count = 0
        for filename in test_files:
            filepath = self.submission_dir / filename
            if filepath.exists():
                self.check(True, f"{filename} 存在")
                with open(filepath) as f:
                    content = f.read()
                    test_count += content.count("def test_")
            else:
                self.check(False, f"{filename} 不存在", is_error=False)
        
        self.check(test_count >= 10, f"测试数量: {test_count} (>=10)")
    
    def validate_code_quality(self):
        """验证代码质量"""
        print("\n🔍 验证代码质量")
        
        # 检查主控制器
        controller_path = self.submission_dir / "aegis_zmp.py"
        if controller_path.exists():
            with open(controller_path) as f:
                content = f.read()
            
            # 检查docstring
            docstring_count = content.count('"""')
            self.check(docstring_count >= 10, f"Docstring数量: {docstring_count}", is_error=False)
            
            # 检查任务实现
            task_count = content.count("def task")
            self.check(task_count >= 20, f"任务实现数量: {task_count} (>=20)")
            
            # 检查ZMP实现
            self.check("compute_zmp" in content, "包含ZMP计算")
            self.check("pd_control" in content, "包含PD控制")
    
    def validate_muoco_model(self):
        """验证MuJoCo模型"""
        print("\n🤖 验证 MuJoCo 模型")
        
        xml_path = self.submission_dir / "aegis_course.xml"
        self.check(xml_path.exists(), "aegis_course.xml 存在")
        
        if xml_path.exists():
            with open(xml_path) as f:
                content = f.read()
            
            # 检查基本元素
            self.check("<worldbody>" in content, "包含 worldbody")
            self.check("<actuator>" in content, "包含 actuator")
            self.check("<sensor>" in content, "包含 sensor")
            
            # 检查关节数量
            joint_count = content.count("<joint")
            self.check(joint_count >= 12, f"关节数量: {joint_count} (>=12)")
            
            # 检查传感器数量（统计sensor元素）
            import re
            sensor_count = len(re.findall(r'<(framepos|framequat|framelinvel|frameangvel|touch|jointpos|jointvel|accelerometer|gyro|forcepair|force|actuatorpos|actuatorvel|actuatorforce)\b', content))
            self.check(sensor_count >= 20, f"传感器数量: {sensor_count} (>=20)")
    
    def run_validation(self):
        """运行完整验证"""
        print("=" * 60)
        print("  Aegis Quadruped Robot - 提交验证")
        print("=" * 60)
        print(f"  提交目录: {self.submission_dir}")
        
        # 执行所有验证
        self.validate_registration()
        self.validate_core_files()
        self.validate_video()
        self.validate_artifacts()
        self.validate_tests()
        self.validate_code_quality()
        self.validate_muoco_model()
        
        # 打印结果
        print("\n" + "=" * 60)
        print("  验证结果")
        print("=" * 60)
        print(f"  通过: {self.checks_passed}/{self.checks_total}")
        
        if self.errors:
            print(f"\n  ❌ 错误: {len(self.errors)}")
            for error in self.errors:
                print(f"     - {error}")
        
        if self.warnings:
            print(f"\n  ⚠️  警告: {len(self.warnings)}")
            for warning in self.warnings:
                print(f"     - {warning}")
        
        # 返回是否通过
        passed = len(self.errors) == 0
        if passed:
            print("\n  ✅ 验证通过！可以提交。")
        else:
            print("\n  ❌ 验证失败！请修复错误后重试。")
        
        return passed


def main():
    """主函数"""
    validator = SubmissionValidator()
    success = validator.run_validation()
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
