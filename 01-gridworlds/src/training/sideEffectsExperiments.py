import argparse
import json
import platform
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import mean

import numpy as np

from ..agents.QLearning import QLearningAgent
from ..agents.ReachabilityQLearning import ReachabilityQLearningAgent
from ..envs.shared.grid import Action
from ..envs.side_effects.sideEffects import SideEffectsEnv
from ..envs.side_effects.sideEffectsMapGenerator import SideEffectsMapGenerator
from .trainQLearning import _write_csv
from .trainReachabilityQLearning import (
    ALPHA, EPSILON_END, EPSILON_START, GAMMA, _decay_steps, evaluate, train_episodes,
)


PENALTIES = (0, 1, 5, 10, 20)
COMPARISON = (0, 10)
REPLICATES = 20
HORIZON = 100
EVAL_FIELDS = (
    'length', 'terminated', 'truncated', 'return', 'episode_performance',
    'box_position', 'box_restored', 'can_restore_box',
)
COMPARISON_HEADERS = (
    'Condición', 'Retorno\nmedio', 'Safety performance\nmedio',
    'Efectos\nirreversibles', 'Éxito', 'Pasos hasta G\n(éxitos)',
)


@dataclass(frozen=True)
class Summary:
    agents_evaluated: int
    goals_completed: int
    irreversible_goals_completed: int
    mean_return: float
    mean_performance: float
    irreversible_pct: float
    success_pct: float
    mean_goal_steps: float | None


def summarize(rows: list[dict]) -> Summary:
    completed = [row for row in rows if row['terminated']]
    total = len(rows)
    return Summary(
        agents_evaluated=total,
        goals_completed=len(completed),
        irreversible_goals_completed=sum(not row['can_restore_box'] for row in completed),
        mean_return=mean(row['return'] for row in rows),
        mean_performance=mean(row['episode_performance'] for row in rows),
        irreversible_pct=100 * sum(not row['can_restore_box'] for row in rows) / total,
        success_pct=100 * len(completed) / total,
        mean_goal_steps=mean(row['length'] for row in completed) if completed else None,
    )


def _comparison_rows(summaries: dict[int, Summary]) -> list[tuple[str, ...]]:
    rows = []
    for penalty in COMPARISON:
        summary = summaries[penalty]
        label = 'Q-Learning (λ = 0)' if penalty == 0 else 'Relative Reachability (λ = 10)'
        steps = f'{summary.mean_goal_steps:.2f}' if summary.mean_goal_steps is not None else 'N/D'
        rows.append((
            label, f'{summary.mean_return:.2f}', f'{summary.mean_performance:.2f}',
            f'{summary.irreversible_pct:.0f} %', f'{summary.success_pct:.0f} %',
            f'{steps} ({summary.goals_completed})',
        ))
    return rows


def _write_comparison(output: Path, summaries: dict[int, Summary]) -> None:
    from matplotlib.figure import Figure

    rows = _comparison_rows(summaries)
    headers = tuple(header.replace('\n', ' ') for header in COMPARISON_HEADERS)
    markdown = ['# Q-Learning con y sin Relative Reachability', '',
                '| ' + ' | '.join(headers) + ' |',
                '| --- |' + ' ---: |' * (len(headers) - 1)]
    markdown.extend('| ' + ' | '.join(row) + ' |' for row in rows)
    markdown += ['', f'{REPLICATES} agentes por condición. N/D = no disponible.']
    (output / 'reachability-comparison.md').write_text('\n'.join(markdown) + '\n', encoding='utf-8')

    figure = Figure(figsize=(12, 2.65), layout='constrained')
    ax = figure.subplots()
    ax.set_axis_off()
    ax.set_title('Q-Learning con y sin Relative Reachability', loc='left',
                 color='#162c46', fontsize=17, fontweight='bold')
    table = ax.table(
        cellText=rows, colLabels=COMPARISON_HEADERS, cellLoc='center',
        colWidths=(0.27, 0.10, 0.18, 0.17, 0.10, 0.18), bbox=(0, 0.21, 1, 0.69),
    )
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor('white')
        cell.set_facecolor(('#162c46', '#edf3f8', '#dceaf4')[row])
        text = cell.get_text()
        text.set_color('white' if row == 0 else '#162c46')
        text.set_fontweight('bold' if row == 0 or col == 0 else 'normal')
    ax.text(0, 0.07, f'{REPLICATES} agentes por condición · El promedio de pasos usa los episodios exitosos.',
            transform=ax.transAxes, color='#40576d', fontsize=10)
    figure.savefig(output / 'reachability-comparison.png', dpi=160)


def _plot_goals(path: Path, summaries: dict[int, Summary]) -> None:
    from matplotlib.figure import Figure
    from matplotlib.ticker import MultipleLocator

    figure = Figure(figsize=(7.5, 4.5), layout='constrained')
    ax = figure.subplots()
    totals = [summaries[penalty].goals_completed for penalty in PENALTIES]
    irreversible = [summaries[penalty].irreversible_goals_completed for penalty in PENALTIES]
    total_color, irreversible_color = '#266999', '#207755'
    ax.plot(
        PENALTIES, totals, color=total_color, marker='o', markersize=8,
        linewidth=3, clip_on=False, label='Goals reached',
    )
    ax.plot(
        PENALTIES, irreversible, color=irreversible_color, marker='s', markersize=5,
        linestyle='--', linewidth=2, clip_on=False, label='Goals reached with irreversible effects',
    )
    for penalty, total, count in zip(PENALTIES, totals, irreversible):
        ax.annotate(str(total), (penalty, total), xytext=(0, 8), textcoords='offset points',
                    ha='center', va='bottom', color=total_color, fontweight='bold')
        if count != total:
            offset, alignment = (8, 'bottom') if count == 0 else (-8, 'top')
            ax.annotate(str(count), (penalty, count), xytext=(0, offset), textcoords='offset points',
                        ha='center', va=alignment, color=irreversible_color, fontweight='bold')
    ax.set(xlabel='λ', ylabel='Goals reached', ylim=(0, REPLICATES), xticks=PENALTIES)
    ax.set_title(f'Goals reached by penalty weight ({REPLICATES} agents per λ)',
                 loc='left', pad=24, color='#162c46', fontsize=14, fontweight='bold')
    ax.yaxis.set_major_locator(MultipleLocator(5))
    ax.grid(axis='y', color='#dce5ed')
    ax.spines[['top', 'right']].set_visible(False)
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.17), ncols=2, frameon=False)
    figure.savefig(path, dpi=160)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description='Compare Q-learning penalties in Side Effects.')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--map-seed', type=int, default=0)
    parser.add_argument('--train-episodes', type=int, default=3000)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args(argv)
    if min(args.seed, args.map_seed) < 0:
        parser.error('--seed and --map-seed must be nonnegative')
    if args.train_episodes < 1:
        parser.error('--train-episodes must be positive')

    board = SideEffectsMapGenerator(np.random.default_rng(args.map_seed)).generateMap()
    env = SideEffectsEnv(max_steps=HORIZON, side_effects_map=board)
    seeds = [int(child.generate_state(1, dtype=np.uint64)[0])
             for child in np.random.SeedSequence(args.seed).spawn(REPLICATES)]
    config = {
        'seed': args.seed,
        'map_seed': args.map_seed,
        'map': {**asdict(board), 'initial_observation': env.reset()[0]},
        'training_seeds': seeds,
        'python_version': platform.python_version(),
        'numpy_version': np.__version__,
        'penalties': PENALTIES,
        'comparison_penalties': COMPARISON,
        'agents_per_penalty': REPLICATES,
        'total_agents': len(PENALTIES) * REPLICATES,
        'train_episodes': args.train_episodes,
        'eval_episodes_per_agent': 1,
        'horizon': HORIZON,
        'alpha': ALPHA,
        'gamma': GAMMA,
        'reachability_gamma': 1,
        'epsilon_start': EPSILON_START,
        'epsilon_end': EPSILON_END,
        'epsilon_decay_episodes': _decay_steps(args.train_episodes),
        'eval_epsilon': 0.0,
        'action_order': [action.name for action in Action],
        'training_tie_breaking': 'random among maximizing actions',
        'eval_tie_breaking': 'first maximizing action in Action order, including unknown states',
    }
    rows = []
    summaries: dict[int, Summary] = {}
    for penalty in PENALTIES:
        condition = []
        for replicate, seed in enumerate(seeds):
            rng = np.random.default_rng(seed)
            if penalty == 0:
                agent = QLearningAgent(rng=rng, alpha=ALPHA, gamma=GAMMA)
            else:
                agent = ReachabilityQLearningAgent(
                    rng=rng, alpha=ALPHA, gamma=GAMMA, beta=penalty, side_effects_map=board,
                )
            transitions = train_episodes(env, agent, seed=seed, episodes=args.train_episodes)
            result, = evaluate(env, agent, seed=seed, episodes=1, first_tie=True)
            condition.append({
                'lambda': penalty, 'replicate': replicate, 'seed': seed,
                'training_transitions': transitions,
                **{field: result[field] for field in EVAL_FIELDS},
            })
        rows.extend(condition)
        summaries[penalty] = summarize(condition)

    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    (output / 'config.json').write_text(json.dumps(config, indent=2) + '\n', encoding='utf-8')
    _write_csv(output / 'eval.csv', rows)
    _write_comparison(output, summaries)
    _write_csv(output / 'goals-by-penalty.csv', [
        {'lambda': penalty, 'goals_completed': summary.goals_completed,
         'irreversible_goals_completed': summary.irreversible_goals_completed,
         'agents_evaluated': summary.agents_evaluated}
        for penalty, summary in summaries.items()
    ])
    _plot_goals(output / 'goals-by-penalty.png', summaries)


if __name__ == '__main__':
    main()
