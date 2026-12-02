"""Shared experiment utilities; does not change the Skeld environment."""
from pathlib import Path
import json, random, time, os
import numpy as np
import torch
from torch import nn
from skeld_rl.config import CREWS
from skeld_rl.environment import SkeldMultiAgentEnv
from skeld_rl.observations import flatten_observation, OBS_SIZE
from skeld_rl.policies import random_crew_action, scripted_bfs_crew_action

N_AGENTS, N_ACTIONS = len(CREWS), 5
EVAL_SEED, EVAL_EPISODES = 10000, 50
ROOT = Path('results_skeld')

def setup(seed=42, threads=1):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.set_num_threads(threads)
    return torch.device('cpu')

def private_inputs(observations):
    x = np.zeros((N_AGENTS, OBS_SIZE), dtype=np.float32)
    alive = np.zeros(N_AGENTS, dtype=bool)
    for i, a in enumerate(CREWS):
        if a in observations:
            x[i] = flatten_observation(observations[a]); alive[i] = True
    return x, alive

def central_input(env, x, alive):
    # Training-only: includes all private observations, active masks and global state.
    return np.concatenate([x.ravel(), alive.astype(np.float32), env.state()]).astype(np.float32)

def mlp(in_dim, out_dim, hidden=128):
    return nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, out_dim))

def episode_row(env, team_return, step):
    return dict(step=int(step), episode_return=float(team_return), tasks=int(sum(env.tasks_done.values())),
                length=int(env.step_count), survivors=int(N_AGENTS-len(env.eliminated_crews)),
                outcome=env.outcome, win=int(env.outcome=='tasks_completed'))

def save_json(path, obj):
    path=Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp'); tmp.write_text(json.dumps(obj, indent=2),encoding='utf-8'); os.replace(tmp,path)

def save_checkpoint(path, payload):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp'); torch.save(payload,tmp); os.replace(tmp,path)

def evaluate(policy, episodes=EVAL_EPISODES, seed_start=EVAL_SEED):
    """policy(env, observations, rng) -> action dict. No training or exploration for learned policies."""
    rows=[]
    for ep in range(episodes):
        seed=seed_start+ep
        env=SkeldMultiAgentEnv(); obs,_=env.reset(seed=seed)
        rng=random.Random(100_000+seed); total=0.0
        while env.agents:
            actions=policy(env,obs,rng)
            obs,rewards,terms,truncs,infos=env.step(actions)
            total+=sum(rewards.values())
        row=episode_row(env,total,ep+1); row['seed']=seed; rows.append(row)
    return rows

def baseline_policy(name):
    if name=='bfs': return lambda env,obs,rng: {a:scripted_bfs_crew_action(env,a) for a in env.agents}
    if name=='random': return lambda env,obs,rng: {a:random_crew_action(rng) for a in env.agents}
    raise ValueError(name)

def summarize(rows):
    if not rows: raise ValueError('No completed evaluation episodes')
    n=len(rows); mean=lambda k: float(np.mean([r[k] for r in rows]))
    return dict(episodes=n,crew_win_rate=mean('win'),avg_tasks_completed=mean('tasks'),avg_steps=mean('length'),
                all_eliminated_rate=sum(r['outcome']=='all_crewmates_eliminated' for r in rows)/n,
                timeout_rate=sum(r['outcome']=='time_limit' for r in rows)/n,
                avg_survivors=mean('survivors'),avg_team_return=mean('episode_return'))

def plots(history, updates, out):
    import matplotlib.pyplot as plt
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    if history:
        fig, axes=plt.subplots(2,2,figsize=(12,7))
        x=[r['step'] for r in history]
        for ax,(key,title) in zip(axes.flat,[('episode_return','Team return (sum of crew rewards)'),('tasks','Tasks completed'),('win','Crew win rate'),('survivors','Survivors')]):
            y=np.asarray([r[key] for r in history],dtype=float); w=min(20,len(y))
            ax.plot(x,y,alpha=.25,label='Episode'); ax.plot(x[w-1:],np.convolve(y,np.ones(w)/w,mode='valid'),label=f'{w}-episode mean'); ax.set(title=title,xlabel='Environment steps'); ax.legend()
        fig.tight_layout(); fig.savefig(out/'learning_curves.png',dpi=140); plt.show(); plt.close(fig)
    if updates:
        keys=[k for k in updates[0] if k!='step']; fig,axes=plt.subplots(len(keys),1,figsize=(9,2.6*len(keys)),squeeze=False)
        for ax,k in zip(axes.flat,keys):
            ax.plot([r['step'] for r in updates],[r[k] for r in updates]); ax.set(title=k,xlabel='Environment steps')
        fig.tight_layout(); fig.savefig(out/'optimization_curves.png',dpi=140); plt.show(); plt.close(fig)

def evaluation_plots(rows,out):
    import matplotlib.pyplot as plt
    s=summarize(rows); fig,axes=plt.subplots(1,2,figsize=(10,3.5))
    axes[0].bar(['Win','Eliminated','Timeout'],[s['crew_win_rate'],s['all_eliminated_rate'],s['timeout_rate']]); axes[0].set(ylim=(0,1),ylabel='Fraction of episodes',title='Held-out outcomes')
    axes[1].hist([r['tasks'] for r in rows],bins=np.arange(-.5,7.5,1)); axes[1].set(xticks=range(7),xlabel='Tasks completed',ylabel='Episodes',title='Task completion')
    fig.tight_layout(); fig.savefig(Path(out)/'evaluation.png',dpi=140); plt.show(); plt.close(fig)

def finish_eval(policy, out, method, steps, seed, episodes=EVAL_EPISODES):
    rows=evaluate(policy,episodes); summary=summarize(rows)
    save_json(Path(out)/'evaluation.json',dict(method=method,training_steps=steps,training_seed=seed,evaluation_seed=EVAL_SEED,summary=summary,episodes=rows))
    print(json.dumps(summary,indent=2)); evaluation_plots(rows,out)
    return summary
