"""Frozen process-group network. The pre-inspection code path never reads observations."""
import json
import hashlib
import math
import torch


def temperature(p, t):
    return (p.double().clamp_min(1e-12).log() / t).softmax(-1)


class Ensemble:
    def __init__(self, bundle, device):
        self.device = device
        self.hashes = json.loads((bundle/'hashes.json').read_text(encoding='utf-8'))
        for name, sha in self.hashes.items():
            if hashlib.sha256((bundle/name).read_bytes()).hexdigest() != sha:
                raise ValueError(f'模型文件校验失败 {name}')
        from v73_model import DeepSymptomGuidedTransformerNet
        from review_baseline import ReviewBaseline
        self.cfg = cfg = json.loads((bundle/'contract.json').read_text(encoding='utf-8'))
        self.models = []
        for name in cfg['weights']:
            net = DeepSymptomGuidedTransformerNet(cfg['groups'])
            net.load_state_dict(torch.load(bundle/name, weights_only=True, map_location='cpu'))
            self.models.append(net.eval().to(device))
        self.review = ReviewBaseline(bundle/cfg['review_baseline']['file'], cfg['observations'], cfg['causes'])
        self.lcd = cfg['lcd']

    def vector(self, row, key):
        raw = [float(row[k]) for k in self.cfg[key]]
        if not all(math.isfinite(x) for x in raw):
            raise ValueError('模型只接收有限数值')
        return raw

    def scale(self, raw, key):
        mu, sd = self.cfg['scalers'][key]
        if len(raw)!=len(mu):
            raise ValueError('模型输入长度不符')
        z = torch.tensor([[(v-m)/s for v,m,s in zip(raw,mu,sd)]],device=self.device,dtype=torch.float32)
        if not torch.isfinite(z).all():
            raise ValueError('超出模型可计算的数值范围')
        return z

    def rerank(self, prob, row):
        m = float(row['lcd_missing_segments'])
        raw = [m,math.log1p(m),max(m-6.,0.),max(6.-m,0.),m==6,m==7,
               row['lcd_incoming_lot_margin_proxy'],row['placement_offset_sim_mm'],row['aoi_wetting_fraction_sim']]
        c = self.lcd
        z = c['intercept'][0]+sum((x-a)/s*w for x,a,s,w in zip(raw,c['mean'],c['scale'],c['coef'][0]))
        driver = 1./(1+math.exp(-z)) if z>=0 else math.exp(z)/(1+math.exp(z))
        p = prob.tolist()
        mass = p[4]+p[7]
        p[4], p[7] = mass*(1-driver), mass*driver
        return p, dict(driver_fraction=driver,display_mass=mass,before=prob.tolist(),layout='6x7')

    @torch.inference_mode()
    def predict(self, values, task):
        cfg=self.cfg
        raw=self.vector(values,'features')
        r=[raw[i]+(raw[26]-raw[28]) for i in range(14,26,2)]
        d=[raw[i]+(raw[27]-raw[29]) for i in range(15,26,2)]
        a=[abs(v) for v in r]+[abs(s-100*math.sqrt(3)*math.pi*p/10800) for s,p in zip(r,d)]
        x=self.scale(raw+[max(a),sum(a)/len(a)],'x')
        if task not in ('diagnosis','preinspection'):
            raise ValueError('未定义的推理任务')
        pre=task=='preinspection'
        profile=cfg['risk_profile' if pre else 'diagnosis_profile']
        base=dict(model_version=profile['version'],model_name=profile['name'],bundle_version=cfg['version'])
        def flagged(lo,hi):
            return [k for k,v,a,b in zip(cfg['features'],raw,lo,hi) if v<a or v>b]
        limits=cfg['ranges']
        base.update(out_of_range=flagged(limits[0],limits[3]),tail_features=flagged(limits[1],limits[2]))
        if pre:
            j=torch.stack([net(x)['risk_logits'][0].double().softmax(-1) for net in self.models]).mean(0)
            j=temperature(j,cfg['risk_temperature']).tolist()
            p=[sum(j[1:])]+[sum(p for k,p in enumerate(j) if k&mask) for mask in (1,2,4)]
            return dict(base,probabilities=p,joint=j,temperature=cfg['risk_temperature'])
        obs=self.vector(values,'observations')
        o=self.scale(obs,'o')
        runs=[net(x,o) for net in self.models]
        def avg(k):
            return torch.stack([v[k][0] for v in runs]).mean(0)
        raw_p=avg('probs_fused')
        p,info=self.rerank(temperature(raw_p,cfg['temperature']),values)
        order=sorted(range(8),key=lambda j:-p[j])
        ids=cfg['causes']
        sets={key:([ids[i] for i in order if p[i]>=item['threshold']] or [ids[order[0]]])
              for key,item in cfg['lac_protocol']['thresholds'].items()}
        ref=self.review.predict_values(obs)
        ref['top1_disagreement']=max(range(8),key=lambda i:ref['probabilities'][i])!=order[0]
        return dict(base,probabilities=p,temperature=cfg['temperature'],full_name=cfg['full_name'],
            belief=(raw_p-avg('u_fused')/8).clamp_min(0).tolist(),attention=avg('post_attn').tolist(),
            lcd_rerank=info,first_two=[ids[i] for i in order[:2]],lac=sets,lac_protocol=cfg['lac_protocol'],
            review_baseline=ref,**{k:float(avg(k)) for k in ['u_obs','u_mfg','u_fused','kappa']})
