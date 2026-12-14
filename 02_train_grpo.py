import argparse,json,re
from pathlib import Path
import torch
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig
from trl import GRPOConfig, GRPOTrainer

MODEL='Qwen/Qwen2.5-3B-Instruct'
GENERAL='Review the evidence, correct unsupported inferences, and retain justified judgments.'
PSYCH='G1: Avoid both over- and under-generalization. G2: Consider alternative attributions without inventing context. G3: Separate immediate change from persistence. G4: Separate rating preference from rating activity.'
def prompt(x,mode):
 info={k:x[k] for k in ('genre','prior_mean','prior_n','other_mean','recent_mean')}
 return [{'role':'user','content':f'History: {json.dumps(info)}. New target-genre rating: 5. No causal context observed. {PSYCH if mode=="psych" else GENERAL} Predict the mean target-genre rating and target-genre share of all ratings over the next 180 days, conditional on at least one target rating. Return only JSON with rating (0.5 to 5) and share (0 to 1).'}]
def parse(c):
 try:
  s=c[0]['content'] if isinstance(c,list) else c
  x=json.loads(re.search(r'\{[^{}]*\}',s).group()); r=float(x['rating']); q=float(x['share'])
  if .5<=r<=5 and 0<=q<=1: return r,q
 except (ValueError,TypeError,KeyError,AttributeError): pass
 return None
def reward(completions,future_mean,future_share,**kwargs):
 result=[]
 for c,y,z in zip(completions,future_mean,future_share):
  v=parse(c); result.append(-1.0 if v is None else 1-0.5*abs(v[0]-y)/4.5-0.5*abs(v[1]-z))
 return result
if __name__=='__main__':
 p=argparse.ArgumentParser(); p.add_argument('--mode',choices=['general','psych'],required=True); p.add_argument('--data',default='pilot_data'); p.add_argument('--steps',type=int,default=30); a=p.parse_args()
 rows=[json.loads(l) for l in (Path(a.data)/'train.jsonl').read_text().splitlines()]; assert rows,'Empty training data'
 ds=Dataset.from_list([dict(prompt=prompt(x,a.mode),future_mean=x['future_mean'],future_share=x['future_share']) for x in rows])
 assert torch.cuda.is_available(),'GPU required'
 tok=AutoTokenizer.from_pretrained(MODEL); tok.padding_side='left'; tok.pad_token=tok.pad_token or tok.eos_token
 bf=torch.cuda.is_bf16_supported(); model=AutoModelForCausalLM.from_pretrained(MODEL,torch_dtype=torch.bfloat16 if bf else torch.float16)
 cfg=GRPOConfig(output_dir=f'runs/{a.mode}',max_steps=a.steps,per_device_train_batch_size=4,num_generations=4,max_prompt_length=512,max_completion_length=96,learning_rate=5e-6,bf16=bf,fp16=not bf,gradient_checkpointing=True,logging_steps=1,save_steps=a.steps,report_to='none',seed=2027)
 trainer=GRPOTrainer(model=model,args=cfg,processing_class=tok,train_dataset=ds,reward_funcs=reward,peft_config=LoraConfig(r=8,lora_alpha=16,target_modules='all-linear',task_type='CAUSAL_LM'))
 trainer.train(); trainer.save_model(f'runs/{a.mode}/final')
