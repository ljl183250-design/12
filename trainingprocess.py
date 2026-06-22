import os
import time
import gym
import numpy as np
from matplotlib import pyplot as plt
from opt_einsum.backends import torch
from scipy.ndimage import gaussian_filter1d
from SACagent import SACAgent


scenario='Pendulum-v1'
env = gym.make(id=scenario)
STATE_DIM = env.observation_space.shape[0]
ACTION_DIM = env.action_space.shape[0]
MEMORY_SIZE = 1000000

agent=SACAgent(state_dim=STATE_DIM,action_dim=ACTION_DIM,memo_capacity=MEMORY_SIZE,alpha=3e-4,beta=3e-4,
               gamma=0.99,tau=0.005,layer1_dim=256,layer2_dim=256,batch_size=256)#todo 实例化智能体

num_episodes = 100
num_steps_per_episode =200
#the directory to save model
current_path=os.path.dirname(os.path.realpath(__file__))
model=current_path+'/models/'
timestamp=time.strftime("%Y%m%d-%H%M%S")
best_reward=env.reward_range[0]
PLOT_REWARD=True
REWARD_BUFFER=[100]
for episode_i in range(num_episodes):
   state,others= env.reset()#每一次执行片段都会重置环境变量
   episode_reward = 0
   for step_i in range(num_steps_per_episode):
       action= agent.get_action(state) #TODO 具体如何选取动作需要用到SAC方法
       next_state,reward,done,trunc,info= env.step(action)#调试还有一些额外信息。
       agent.add_memo(state, action, reward, next_state, done)
       episode_reward += reward
       state=next_state
       agent.update()#todo //更新神经网络参数
       if done:
    
           break
   REWARD_BUFFER.append(episode_reward)
   avg_reward=np.mean(REWARD_BUFFER)
   if avg_reward > best_reward:
      best_reward = avg_reward
      torch.save(agent.actor.state_dict() ,model+f'sac_actor_{timestamp}.pt')
      print(f'...saving model with best reward {best_reward}')
   print(f'Episode reward: {episode_i}','reward %.1f'% episode_reward,'avg_reward %.1f'% avg_reward)


env.close()
if PLOT_REWARD:
    plt.plot(np.arange(len(REWARD_BUFFER)), REWARD_BUFFER,color='purple',alpha=0.5,label='reward')
    plt.plot(np.arange(len(REWARD_BUFFER)), gaussian_filter1d(REWARD_BUFFER,sigma=5),color='red',label='reward')
    plt.xlabel('Episode')
    plt.ylabel('episode Reward')
    plt.title('Reward')
    plt.show()
