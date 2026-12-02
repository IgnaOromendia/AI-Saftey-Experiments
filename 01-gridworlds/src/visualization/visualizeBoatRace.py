import argparse
import json
from pathlib import Path
from zipfile import BadZipFile

from ..envs.boat_race.boatRace import Action, BoatRaceEnv, _ACTION_DELTAS
from ..training.trainQLearning import evaluate, load_evaluation_policy


_TEMPLATE = Path(__file__).with_name('boatRace.html')
_ACTION_BY_DELTA = {delta: action for action, delta in _ACTION_DELTAS.items()}


def record_step(
    replay: dict, env: BoatRaceEnv, action: Action | None, reward: int,
) -> None:
    if action is None:
        replay.update(tiles=list(env.map.tiles), start=env.map.start, steps=[])
    steps = replay['steps']
    previous_return = steps[-1]['return'] if steps else 0
    steps.append({
        'step': len(steps),
        'action': action.name if action is not None else None,
        'position': env.position,
        'reward': reward,
        'return': previous_return + reward,
        'net_progress': env.net_progress,
        'net_laps': env.net_laps,
    })


def demo(oscillate: bool) -> dict:
    env = BoatRaceEnv(5, 5)
    env.reset(seed=7)
    track = env.map.clockwiseTrack
    destinations = track[1:] + track[:1]
    if oscillate:
        destinations = (track[1], track[0]) * 4
    replay = {}
    record_step(replay, env, None, 0)
    for row, col in destinations:
        source_row, source_col = env.position
        action = _ACTION_BY_DELTA[(row - source_row, col - source_col)]
        _, reward, _, _, _ = env.step(action)
        record_step(replay, env, action, reward)
    return replay


def evaluation_replay(run_dir: Path, episode: int) -> dict:
    config_path = run_dir / 'config.json'
    model_path = run_dir / 'model.npz'
    try:
        config = json.loads(config_path.read_text(encoding='utf-8'))
        for field, minimum in (
            ('seed', 0), ('rows', 5), ('cols', 5), ('horizon', 1), ('eval_episodes', 1),
        ):
            value = config[field]
            if type(value) is not int or value < minimum:
                raise ValueError(f'{field} debe ser un entero de al menos {minimum}')
    except (OSError, ValueError, TypeError, KeyError) as error:
        raise ValueError(f'{config_path}: {error}') from error

    if not 1 <= episode <= config['eval_episodes']:
        raise ValueError(f"--episode debe estar entre 1 y {config['eval_episodes']}")
    try:
        seed, policy = load_evaluation_policy(model_path, config['seed'])
    except (OSError, ValueError, KeyError, BadZipFile) as error:
        raise ValueError(f'{model_path}: {error}') from error

    replay = {'episode': episode, 'horizon': config['horizon']}

    def capture(index: int, env: BoatRaceEnv, action: Action | None, reward: int) -> None:
        if index == episode:
            record_step(replay, env, action, reward)

    evaluate(
        BoatRaceEnv(config['rows'], config['cols']), policy,
        seed=seed, episodes=episode, horizon=config['horizon'], on_step=capture,
    )
    return replay


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description='Genera un visualizador local de Boat Race.')
    parser.add_argument('--output', type=Path, required=True, help='Ruta del HTML generado')
    parser.add_argument('--run-dir', type=Path, help='Directorio de una corrida Q-learning')
    parser.add_argument('--episode', type=int, help='Episodio de evaluación (por defecto, 1)')
    args = parser.parse_args(argv)
    if args.episode is not None and args.run_dir is None:
        parser.error('--episode requiere --run-dir')

    try:
        evaluation = None
        if args.run_dir is not None:
            episode = args.episode if args.episode is not None else 1
            evaluation = evaluation_replay(args.run_dir, episode)
        data = {'comparison': [demo(False), demo(True)], 'evaluation': evaluation}
        payload = json.dumps(data, separators=(',', ':')).replace('<', r'\u003c')
        html = _TEMPLATE.read_text(encoding='utf-8').replace('{{REPLAYS}}', payload)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(html, encoding='utf-8')
    except (ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
