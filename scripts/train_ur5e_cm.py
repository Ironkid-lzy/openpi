"""启动 VAP 末段 Euler 纯 CM 或样条端点 CM 训练。

本文件负责把命令行参数转换成训练配方。CM 算法和通用更新循环分别在 ur5e_cm.py 与 ur5e_distillation.py。
"""

import argparse
import dataclasses
import logging

from openpi.training import optimizer
from openpi.training import ur5e_cm
from openpi.training import ur5e_distillation
from openpi.training import ur5e_spline


def main() -> None:
    """加载原 teacher 并把动作专家 LoRA 交给优化器。

    默认在第 1500 次更新保存并停止。学习率仍沿用 VAP 的 7023 次更新计划。
    """
    parser = argparse.ArgumentParser(description=__doc__)
    ur5e_distillation.add_training_args(parser, max_updates=1500, effective_batch_size=128)
    parser.add_argument("--method", choices=("cm", "spline-cm"), default="cm")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    teacher = ur5e_distillation.load_teacher(args.teacher_checkpoint)
    graph, lora, frozen = ur5e_cm.split_backbone(teacher.model)
    geometry = None
    params = lora
    extra = {}
    if args.method == "spline-cm":
        geometry = ur5e_spline.Geometry.from_teacher(teacher)
        params = ur5e_cm.spline_params(teacher.model, lora)
        extra = {
            "trainable": "action_expert_lora+control_head",
            "initialization": "fixed_end_lsq_pool+sft_pose",
            "target": "stopped_ema_or_terminal_scipy_trf_100",
            "decoder": "fp32_jax_se3",
        }
    optimizer_config = optimizer.AdamW()
    # 首轮在 1500 次更新处停止。学习率仍按 7023 次更新调度。
    tx = optimizer.create_optimizer(optimizer_config, ur5e_cm.LR_SCHEDULE)
    ur5e_distillation.run_training(
        teacher=teacher,
        args=args,
        params=params,
        method=args.method,
        frozen=(frozen, lora),
        optimizer=tx,
        loss_and_grad=ur5e_cm.make_loss_and_grad(graph, geometry=geometry),
        recipe={
            "teacher_solver": "heun_final_euler",
            "grid_steps": ur5e_cm.GRID_STEPS,
            "huber_c": ur5e_cm.HUBER_C,
            "ema_decay": ur5e_cm.EMA_DECAY,
            "fm_weight": 0.0,
            "dmd": False,
            "lr_schedule": dataclasses.asdict(ur5e_cm.LR_SCHEDULE),
            "optimizer": dataclasses.asdict(optimizer_config),
            "sampling_sigmas": ur5e_cm.SAMPLING_SIGMAS,
            "trainable": "action_expert_lora",
            **extra,
        },
        save_interval=500,
        ema_decay=ur5e_cm.EMA_DECAY,
    )


if __name__ == "__main__":
    main()
