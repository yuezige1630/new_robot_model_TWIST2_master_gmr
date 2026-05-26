#!/usr/bin/env python3
"""Sim2sim playback entrypoint for gensong_wheel 19-DOF teleop policies."""

from legged_gym.envs import *
from legged_gym.gym_utils import get_args
from play import play


def main():
    args = get_args()
    if args.task == "h1_mimic":
        args.task = "gensong_wheel_stu_rl"
    if args.proj_name == "h1":
        args.proj_name = "gensong_wheel_stu_rl"
    if args.exptid is None:
        args.exptid = "gensong_wheel_stu_rl"

    play(args)


if __name__ == "__main__":
    main()
