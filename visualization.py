# gpt code

"""Анимация звеньев и центров масс модели Vizner в декартовом пространстве.

Зависимости: python -m pip install numpy matplotlib pillow
Для графического окна, если нет Tk/Qt: python -m pip install PyQt6
Запуск: python visualization.py
Сохранение GIF без графического окна: python visualization.py --save motion.gif
"""

import argparse

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
import numpy as np

from vizner import Vizner


def cylindrical_to_cartesian(positions):
    """Преобразовать массив координат [theta (радианы), r, z] в [x, y, z]."""
    theta, radius, height = np.asarray(positions, dtype=float).T
    return np.column_stack((radius * np.cos(theta), radius * np.sin(theta), height))


def demo_motion(phase, robot):
    """Состояние {q1, q2, q3} для демонстрационного движения приводов."""
    q1_min, q1_max = np.array(robot.actuators_limits['q1'])/2
    q2_min, q2_max = np.array(robot.actuators_limits['q2'])/2
    q3_min, q3_max = np.array(robot.actuators_limits['q3'])/1.5
    q1 = q1_min + (q1_max - q1_min) * phase / (2 * np.pi)
    q2 = (q2_min + q2_max) / 2 + (q2_max - q2_min) / 2 * np.sin(phase)
    q3 = (q3_min + q3_max) / 2 - (q3_max - q3_min) / 2 * np.cos(phase)
    return {'q1': q1, 'q2': q2, 'q3': q3}


def linkage_segments(robot, state, positions):
    """Концы звеньев в XYZ для состояния и результата forward_kinematics(state).

    Предполагается параллелограмм: два звена длиной l2 соединяют
    вертикальные перемычки d1 и d2 длиной d. Звено l3 вертикально,
    его нижний конец — end_effector. Геометрия нужна только для рисунка.
    Центры масс берутся из модели без поправок.
    """
    q1 = state['q1']
    q2 = state['q2']
    l1, l2, l3, d = (robot.params[name] for name in ('l1', 'l2', 'l3', 'd'))
    radius = l2 * np.cos(q2)
    height = l1 + l2 * np.sin(q2)

    base = [q1, 0, 0]
    left_lower = [q1, 0, l1]
    left_upper = [q1, 0, l1 + d]
    right_lower = [q1, radius, height]
    right_upper = [q1, radius, height + d]
    tip = positions['end_effector']
    slider_top = [tip[0], tip[1], tip[2] + l3]

    endpoints = {
        'l1': [base, left_lower],
        'd1': [left_lower, left_upper],
        'l2': [left_lower, right_lower],
        'l2_1': [left_upper, right_upper],
        'd2': [right_lower, right_upper],
        'l3': [tip, slider_top],
    }
    return {name: cylindrical_to_cartesian(pair) for name, pair in endpoints.items()}


def create_animation(robot, duration=12, fps=30):
    """Создать анимацию: duration — длительность цикла в секундах."""
    if duration <= 0 or fps <= 0:
        raise ValueError('Длительность и частота кадров должны быть положительными.')

    frame_count = max(2, round(duration * fps))
    phases = np.linspace(0, 2 * np.pi, frame_count, endpoint=False)
    initial_state = demo_motion(phases[0], robot)
    names = list(robot.forward_kinematics(initial_state))

    # Фиксированные границы по всему циклу, чтобы камера не прыгала при движении.
    trajectory = []
    for phase in phases:
        state = demo_motion(phase, robot)
        positions = robot.forward_kinematics(state)
        centers = cylindrical_to_cartesian([positions[name] for name in names])
        segments = linkage_segments(robot, state, positions)
        trajectory.append(np.vstack([centers, *segments.values()]))
    trajectory = np.asarray(trajectory)
    lower = trajectory.min(axis=(0, 1))
    upper = trajectory.max(axis=(0, 1))
    center = (lower + upper) / 2
    half_span = max(float(np.max(upper - lower)) * 0.6, 0.1)

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    ax.set(xlabel='X', ylabel='Y', zlabel='Z')
    ax.set_xlim(center[0] - half_span, center[0] + half_span)
    ax.set_ylim(center[1] - half_span, center[1] + half_span)
    ax.set_zlim(center[2] - half_span, center[2] + half_span)
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=25, azim=40)

    colors = plt.get_cmap('tab10').colors
    points = [
        ax.scatter([], [], [], s=65, color=colors[index % len(colors)],
                   label=name, depthshade=False)
        for index, name in enumerate(names)
    ]
    lines = {
        name: ax.plot([], [], [], color=colors[names.index(name) % len(colors)],
                      linewidth=3, alpha=0.8)[0]
        for name in segments
    }
    ax.legend(loc='upper left')
    title = ax.set_title('')
    fig.tight_layout()

    def update(frame):
        state = demo_motion(phases[frame], robot)
        positions = robot.forward_kinematics(state)
        xyz = cylindrical_to_cartesian([positions[name] for name in names])
        for point, (x, y, z) in zip(points, xyz):
            point._offsets3d = ([x], [y], [z])
        for name, endpoints in linkage_segments(robot, state, positions).items():
            lines[name].set_data_3d(*endpoints.T)
        q1, q2, q3 = (state[name] for name in ('q1', 'q2', 'q3'))
        title.set_text(
            f'Vizner — звенья, центры масс и end_effector\n'
            f'q1 = {np.degrees(q1):.1f}°   q2 = {np.degrees(q2):.1f}°   q3 = {q3:.2f}'
        )
        return (*points, *lines.values(), title)

    animation = FuncAnimation(
        fig, update, frames=frame_count, init_func=lambda: update(0),
        interval=1000 / fps, blit=False, repeat=True,
    )
    return fig, animation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--save', metavar='FILE.gif', help='Сохранить анимацию в GIF.')
    args = parser.parse_args()

    fig, animation = create_animation(Vizner())
    if args.save:
        animation.save(args.save, writer=PillowWriter(fps=30))
        plt.close(fig)
        print(f'Анимация сохранена: {args.save}')
    else:
        plt.show()




if __name__ == '__main__':
    main()
