import argparse,json,importlib
from pathlib import Path
import torch,pandas as pd
from transformers import AutoTokenizer,AutoModelForCausalLM
from peft import PeftModel
m=importlib.import_module('02_train_grpo')
p=argparse.ArgumentParser(); p.add_argument('--data',default='pilot_data'); p.add_argument('--split',choices=['validation','test'],default='validation'); a=p.parse_args()
rows=[json.loads(l) for l in (Path(a.data)/f'{a.split}.jsonl').read_text().splitlines()]; assert rows
out=[]
for mode in ('general','psych'):
 for trained in (False,True):
  tok=AutoTokenizer.from_pretrained(m.MODEL); model=AutoModelForCausalLM.from_pretrained(m.MODEL,torch_dtype='auto').cuda()
  if trained: model=PeftModel.from_pretrained(model,f'runs/{mode}/final')
  model.eval()
  for x in rows:
   ids=tok.apply_chat_template(m.prompt(x,mode),add_generation_prompt=True,return_tensors='pt').cuda()
   with torch.inference_mode(): y=model.generate(ids,max_new_tokens=96,do_sample=False,pad_token_id=tok.eos_token_id)
   v=m.parse(tok.decode(y[0,ids.shape[1]:],skip_special_tokens=True)); out.append(dict(dataset=x['dataset'],user=x['user'],genre=x['genre'],mode=mode,trained=trained,valid=v is not None,rating_error=abs(v[0]-x['future_mean']) if v else 4.5,share_error=abs(v[1]-x['future_share']) if v else 1.0))
  del model; torch.cuda.empty_cache()
df=pd.DataFrame(out); df.to_csv(f'{a.split}_results.csv',index=False); print(df.groupby(['mode','trained'])[['valid','rating_error','share_error']].mean())
