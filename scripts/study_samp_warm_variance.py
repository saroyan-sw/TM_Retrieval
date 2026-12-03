"""Paired audit of transferring VBEM's mean versus its mean AND variance."""
import json
from dataclasses import replace
from pathlib import Path
import numpy as np
from tmbench.solvers.bayes import Design, prvbem, prsamp
from tmbench.solvers.prvamp.utils import phase_nmse
from run_i12 import simulate, read_json


def main():
    cfg=read_json(Path('configs/benchmarks/iccp2017_corrected_validation.json'))
    records=[]
    out=Path('runs/repair_samp_warm_variance.json')
    for regime,group,sigma in [('gaussian',1,0.),('amplitude',2,1.)]:
        for trial in range(3):
            case=('diagnostic',regime,256,12,sigma,trial,group,False)
            X,y,truth,(noise,prior),seed=simulate(case,cfg)
            design=Design(X,gram=True)
            warm=prvbem(design,y,noise,prior,dict(max_iter=50,learn_noise=False,learn_prior=False),[*seed,12,606])
            for policy,variance in [('posterior',warm.variance),('prior',np.full(design.N,prior))]:
                result=prsamp(design,y,noise,prior,dict(max_iter=50,damping=.1,min_iter=10,tol=1e-7),
                              [*seed,12],initial=replace(warm,variance=variance))
                record=dict(regime=regime,trial=trial,variance_policy=policy,
                    phase_nmse=phase_nmse(result.x,truth),
                    ambiguity_nmse=phase_nmse(result.x,truth,allow_conjugation=np.isrealobj(X)),
                    residual=result.history[-1]['relative_amplitude_residual'])
                records.append(record)
                print(record,flush=True)
                out.write_text(json.dumps(records,indent=2)+'\n')


if __name__=='__main__':
    main()
