"""Score fixed assignments with a categorical boosted tree fit on 2025 only."""
from catboost import CatBoostClassifier
from sklearn.metrics import roc_auc_score
from replay import metadata
from prepare_panel import history
import pandas as pd
import numpy as np


def design(meta,prior,burst):
    frame=pd.DataFrame(meta,columns=['destination','carrier','month','hour','alternate'])
    frame['hour']=frame.hour.astype(int)//4
    frame['earlier']=prior
    frame['recent']=burst
    return frame


class Trees:
    def __init__(self,later,context):
        self.model=CatBoostClassifier(iterations=250,learning_rate=.05,depth=5,l2_leaf_reg=5,
            loss_function='Logloss',random_seed=101,thread_count=1,verbose=False,allow_writing_files=False)
        self.model.fit(design(metadata(later),later.prior60.to_numpy(),later.prior15.to_numpy()),later.wait,cat_features=list(range(5)))
        self.frame=design(context.plan['meta'],0,0)
        self.sites=context.plan['sites']
        self.minutes=context.plan['times']
        self.reference=self.predict(context.plan['original'],context.original)
        mask=context.large
        observed=context.test.wait.to_numpy()[mask]
        estimates=self.reference[mask]
        self.stats=dict(expected=estimates.sum(),observed=int(observed.sum()),brier=np.mean((observed-estimates)**2),area=roc_auc_score(observed,estimates))

    def predict(self,selection,outcome):
        frame=self.frame.iloc[selection].copy()
        frame['earlier']=outcome['prior']
        frame['recent']=history(self.sites[selection],self.minutes[selection],15)
        return self.model.predict_proba(frame,thread_count=1)[:,1]
