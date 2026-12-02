import streamlit as st
import pandas as pd
import numpy as np
from engine import CHANNELS,sample,fit,optimize,response
st.set_page_config(page_title='Media Investment Lab',layout='wide')
st.title('Media Investment Lab'); st.caption('Synthetic case study | Weekly budget allocation | Scenario projections, not causal estimates')
df=sample(); model,metrics=fit(df); historical=df[CHANNELS].mean(); total=st.slider('Weekly media budget',10000,60000,int(historical.sum()),1000)
base,opt=optimize(historical,model,total); before=response(base,model).sum(); after=response(opt,model).sum()
a,b,c=st.columns(3); a.metric('Holdout R²',f'{metrics["R2"]:.3f}'); b.metric('Holdout MAE',f'{metrics["MAE"]:.1f} leads'); c.metric('Projected media lead uplift',f'{(after/before-1)*100:.1f}%')
st.subheader('Recommended weekly allocation'); table=pd.DataFrame({'Current mix':base,'Optimised mix':opt},index=CHANNELS); st.bar_chart(table); st.dataframe(table.round(0))
st.subheader('Channel response curves'); grid=np.linspace(0,total,100); st.line_chart(pd.DataFrame([response(np.repeat(v,4),model) for v in grid],index=grid,columns=CHANNELS)); st.caption('Steady-state incremental media leads versus weekly channel spend. Fixed adstock and saturation assumptions.')
st.subheader('Historical synthetic leads'); st.line_chart(df.set_index('week').leads); st.download_button('Export allocation',table.to_csv(),'allocation.csv'); st.download_button('Export synthetic data',df.to_csv(index=False),'sample_data.csv')
