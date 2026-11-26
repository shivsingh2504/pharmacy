from __future__ import annotations
import csv, gzip, json
from pathlib import Path
import numpy as np
import pandas as pd

SEED = 20261121
START = '2022-01-01'
END = '2026-11-21'
OUT = Path(__file__).resolve().parent

# Generic medicines/forms are based on India's NLEM 2022 and the Jan Aushadhi product catalogue.
# Inclusion means commonly used/essential-care context, not a sales ranking or treatment advice.
medicines = [
('MED001','Paracetamol','500 mg','tablet','fever/pain','acute',9.0,3,120,5.0),
('MED002','Paracetamol','650 mg','tablet','fever/pain','acute',8.0,3,120,6.0),
('MED003','Cetirizine','10 mg','tablet','allergy','seasonal',4.0,3,90,3.0),
('MED004','ORS','WHO low-osmolarity','sachet','rehydration','seasonal',3.0,4,100,18.0),
('MED005','Pantoprazole','40 mg','tablet','gastrointestinal','chronic',7.0,4,100,8.0),
('MED006','Metformin','500 mg','tablet','diabetes','chronic',7.0,4,100,4.0),
('MED007','Metformin','500 mg','SR tablet','diabetes','chronic',5.0,4,90,7.0),
('MED008','Amlodipine','5 mg','tablet','hypertension','chronic',5.0,4,90,4.0),
('MED009','Telmisartan','40 mg','tablet','hypertension','chronic',5.0,5,90,8.0),
('MED010','Atorvastatin','10 mg','tablet','cardiovascular risk','chronic',4.0,5,90,6.0),
('MED011','Levothyroxine','50 mcg','tablet','thyroid','chronic',4.0,5,90,3.0),
('MED012','Iron + Folic Acid','100 mg + 0.5 mg','tablet','nutrition','steady',3.0,5,80,2.0),
('MED013','Albendazole','400 mg','tablet','antiparasitic','campaign',1.1,6,50,5.0),
('MED014','Amoxicillin','500 mg','capsule','antibiotic','acute',2.4,4,70,9.0),
('MED015','Amoxicillin + Clavulanic Acid','625 mg','tablet','antibiotic','acute',2.0,5,65,18.0),
('MED016','Azithromycin','500 mg','tablet','antibiotic','acute',1.6,5,60,12.0),
('MED017','Cefixime','200 mg','tablet','antibiotic','acute',1.5,5,60,12.0),
('MED018','Diclofenac','50 mg','tablet','pain/inflammation','steady',2.5,4,70,4.0),
('MED019','Domperidone','10 mg','tablet','gastrointestinal','steady',2.8,4,75,4.0),
('MED020','Salbutamol','100 mcg','inhaler','respiratory','seasonal',1.0,6,45,90.0),
('MED021','Budesonide + Formoterol','200/6 mcg','inhaler','respiratory','seasonal',0.7,7,40,180.0),
('MED022','Insulin human','100 IU/ml','vial','diabetes','chronic',0.8,5,35,130.0),
('MED023','Vitamin D3','60000 IU','capsule','supplement','steady',2.0,4,60,12.0),
('MED024','Ondansetron','4 mg','tablet','antiemetic','steady',1.8,4,60,4.0),
('MED025','Amoxicillin','250 mg/5 ml','oral suspension','antibiotic','seasonal',1.1,5,45,35.0),
]
med_cols=['medicine_id','generic_name','strength','dosage_form','therapy_group','demand_profile','base_units_per_store_day','supplier_base_lead_days','typical_order_pack_units','illustrative_unit_cost_inr']
med_df=pd.DataFrame(medicines,columns=med_cols)
med_df['illustrative_unit_cost_inr']=med_df['illustrative_unit_cost_inr'].round(2)
med_df.to_csv(OUT/'medicine_catalog_synthetic.csv',index=False)

locations=[
('PH001','Maharashtra','Mumbai','urban_high'),('PH002','Maharashtra','Nagpur','tier2'),
('PH003','Karnataka','Bengaluru','urban_high'),('PH004','Karnataka','Mysuru','tier2'),
('PH005','Delhi','New Delhi','urban_high'),('PH006','Uttar Pradesh','Lucknow','tier2'),
('PH007','Tamil Nadu','Chennai','urban_high'),('PH008','Tamil Nadu','Coimbatore','tier2'),
('PH009','West Bengal','Kolkata','urban_high'),('PH010','West Bengal','Siliguri','tier2'),
('PH011','Gujarat','Ahmedabad','urban_high'),('PH012','Gujarat','Rajkot','tier2'),
('PH013','Rajasthan','Jaipur','urban_high'),('PH014','Rajasthan','Jodhpur','tier2'),
('PH015','Assam','Guwahati','urban_high'),('PH016','Assam','Dibrugarh','tier2'),
]
loc_df=pd.DataFrame(locations,columns=['pharmacy_id','state','city','store_type'])
loc_df['synthetic_location']=True
loc_df.to_csv(OUT/'pharmacy_locations_synthetic.csv',index=False)

dates=pd.date_range(START,END,freq='D')
rng=np.random.default_rng(SEED)

# State-specific approximate monsoon windows used only to create simulation seasonality.
monsoon={'Maharashtra':(6,9),'Karnataka':(6,9),'Delhi':(7,9),'Uttar Pradesh':(7,9),'Tamil Nadu':(10,12),'West Bengal':(6,9),'Gujarat':(6,9),'Rajasthan':(7,9),'Assam':(6,9)}
rows=[]
for loc in locations:
    pharmacy_id,state,city,store_type=loc
    store_scale=(1.45 if store_type=='urban_high' else 0.75)*rng.lognormal(0,0.12)
    for med in medicines:
        mid,name,strength,form,therapy,profile,base,lead_base,pack,cost=med
        # Stable but varied pharmacy x medicine demand scale.
        mean=base*store_scale*rng.lognormal(0,0.20)
        if profile=='chronic': mean*=1.05
        disp=5.0
        mon_start,mon_end=monsoon[state]
        demand=[]; sold=[]; lost=[]; opening=[]; receipts=[]; closing=[]; stockouts=[]; lead_obs=[]
        on_hand=max(int(mean*12),pack)
        pipeline=[]
        inv_position=on_hand
        reorder_point=max(pack,int(mean*(lead_base+2)))
        target=max(pack*2,int(mean*(lead_base+7)))
        weekday_factor=np.array([1.12,1.08,1.05,1.02,1.03,0.92,0.78])
        for i,d in enumerate(dates):
            # Arrivals scheduled on or before today.
            arrived=sum(q for arrival,q in pipeline if arrival==i)
            pipeline=[(a,q) for a,q in pipeline if a!=i]
            on_hand+=arrived
            # Nonzero, interpretable seasonal multipliers; no diagnosis or prescription inference.
            month=d.month
            season=1.0
            if profile in ('acute','seasonal'):
                if month in (12,1,2): season*=1.25
                if month in (mon_start,mon_start+1) or (mon_end==12 and month==1): season*=1.18
                if profile=='seasonal' and month in (3,4,5): season*=1.10
            if profile=='campaign' and month in (2,8): season*=1.65
            # modest trend and pandemic-era recovery are deliberately bounded.
            trend=1.0+min(i/len(dates),1)*0.10
            mu=max(0.05,mean*season*weekday_factor[d.weekday()]*trend)
            # Negative binomial counts allow over-dispersion and occasional demand spikes.
            p=disp/(disp+mu)
            qty=int(rng.negative_binomial(disp,p))
            # Rare local surge (e.g. outbreak or temporary demand shock).
            if rng.random()<0.003:
                qty+=int(rng.poisson(mean*5))
            op=on_hand
            actual=min(on_hand,qty)
            shortage=max(0,qty-actual)
            on_hand-=actual
            demand.append(qty); sold.append(actual); lost.append(shortage); opening.append(op)
            receipts.append(arrived); closing.append(on_hand); stockouts.append(int(shortage>0)); lead_obs.append(lead_base)
            inv_position=on_hand+sum(q for _,q in pipeline)
            if inv_position<=reorder_point:
                # Supplier/state-specific stochastic lead times, occasional disruptions.
                lead=max(1,int(rng.normal(lead_base, max(1,lead_base*0.18))))
                if rng.random()<0.12: lead+=int(rng.integers(3,11))
                order=max(pack,target-inv_position)
                # Small chance of partial fulfillment.
                if rng.random()<0.035: order=max(pack,int(order*rng.uniform(.5,.8)))
                pipeline.append((min(i+lead,len(dates)+1),order))
                inv_position+=order
                lead_obs[-1]=lead
        x=pd.DataFrame({
            'date':dates,'pharmacy_id':pharmacy_id,'state':state,'city':city,'store_type':store_type,
            'medicine_id':mid,'generic_name':name,'strength':strength,'dosage_form':form,'therapy_group':therapy,
            'demand_profile':profile,'opening_stock_units':opening,'receipts_units':receipts,
            'demand_units_simulated':demand,'units_sold':sold,'unmet_demand_units_simulated':lost,
            'closing_stock_units':closing,'stockout_today':stockouts,'supplier_lead_days_observed':lead_obs,
            'unit_cost_inr_synthetic':cost
        })
        # Features computed strictly from information available through the prior day.
        x['sales_lag_1d']=x['units_sold'].shift(1)
        x['sales_mean_7d_prior']=x['units_sold'].shift(1).rolling(7,min_periods=3).mean()
        x['sales_mean_28d_prior']=x['units_sold'].shift(1).rolling(28,min_periods=7).mean()
        x['stockout_count_28d_prior']=x['stockout_today'].shift(1).rolling(28,min_periods=7).sum()
        x['day_of_week']=x['date'].dt.dayofweek.astype('int8')
        x['month']=x['date'].dt.month.astype('int8')
        x['is_weekend']=x['day_of_week'].isin([5,6]).astype('int8')
        # Seven-day future label: any actual stockout from tomorrow through day 7.
        future=np.zeros(len(x),dtype='float32')
        s=np.asarray(stockouts,dtype='int8')
        for h in range(1,8):
            future[:-h]=np.maximum(future[:-h],s[h:])
        future[-7:]=np.nan
        x['stockout_next_7d']=future
        x['stockout_label_complete']=(~np.isnan(future)).astype('int8')
        rows.append(x)

all_df=pd.concat(rows,ignore_index=True)
all_df['date']=all_df['date'].dt.strftime('%Y-%m-%d')
# File compresses well; provide CSV.GZ to keep download manageable.
all_df.to_csv(OUT/'india_pharmacy_stockout_synthetic_2022_2026.csv.gz',index=False,compression='gzip')

# Compact dataset profile for README and downstream use.
valid=all_df['stockout_next_7d'].notna()
summary={
 'synthetic':True,'random_seed':SEED,'start_date':START,'end_date':END,
 'rows':int(len(all_df)),'pharmacies':int(all_df.pharmacy_id.nunique()),
 'states':sorted(all_df.state.unique().tolist()),'medicines':int(all_df.medicine_id.nunique()),
 'stockout_today_rate':round(float(all_df.stockout_today.mean()),5),
 'stockout_next_7d_rate_complete_rows':round(float(all_df.loc[valid,'stockout_next_7d'].mean()),5),
 'label_complete_rows':int(valid.sum()),'label_incomplete_final_days_rows':int((~valid).sum()),
 'source_context':['India NLEM 2022','Jan Aushadhi public product catalogue','HMIS state/month medicine stock data through FY 2021-22','public PMBI sales reports through FY 2025-26'],
 'warning':'All store-level pharmacy locations, daily quantities, demand, receipts, stock, lead times, costs and stockout labels are simulated. They are not observed pharmacy records.'
}
(OUT/'dataset_profile.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')

readme=f'''# Indian Pharmacy Stockout Risk Dataset (Synthetic)

## Files
- `india_pharmacy_stockout_synthetic_2022_2026.csv.gz` — daily pharmacy × medicine panel, compressed CSV.
- `medicine_catalog_synthetic.csv` — 25 commonly used/essential-care medicine formulations and simulation parameters.
- `pharmacy_locations_synthetic.csv` — 16 fictional store locations across 9 Indian states/UTs.
- `dataset_profile.json` — generation summary and target prevalence.
- `generate_dataset.py` — deterministic generator (seed {SEED}).

## Coverage
- Dates: {START} through {END} (daily).
- Rows: {len(all_df):,} (16 fictional pharmacies × 25 medicine SKUs × {len(dates):,} days).
- Geography: Maharashtra, Karnataka, Delhi, Uttar Pradesh, Tamil Nadu, West Bengal, Gujarat, Rajasthan, and Assam (9 states/UTs).
- Medicine list: generic names, strengths, and forms selected as common/essential-care examples, informed by India's NLEM 2022 and Jan Aushadhi catalogue. This is not a ranked sales list or medical guidance.

## Intended ML task
Predict `stockout_next_7d` from information available as of the row date. A positive label means the simulated inventory process has at least one stockout during the next seven days. The final seven days per pharmacy-medicine series have incomplete future windows and `stockout_next_7d` is blank; exclude them from supervised training.

Useful features include `opening_stock_units`, `receipts_units`, lagged sales, prior 7/28-day sales averages, prior stockout counts, weekday, month, state, pharmacy, and medicine attributes. Treat `units_sold`, `demand_units_simulated`, `unmet_demand_units_simulated`, `closing_stock_units`, `stockout_today`, and `stockout_next_7d` as outcome/history fields; don't use same-day outcome fields to predict the future label. For a strict deployment-style model, also exclude same-day `receipts_units` if the receipt is not known at prediction time.

Use a time split (for example, train through 2025, validate Jan–Jun 2026, test Jul–Nov 2026), and report recall/precision, PR-AUC, and expected cost of missed stockouts vs unnecessary reorder alerts. Compare against a simple reorder-point rule.

## What is simulated
All pharmacy IDs/locations, transactions, daily demand, stock levels, supplier lead times, replenishments, unit costs, and labels are synthetic. Demand is generated with medicine-specific baseline rates, weekday effects, bounded trend, acute/seasonal patterns, state-specific approximate monsoon timing, over-dispersed counts, and occasional spikes. Inventory follows a reorder-point policy with stochastic supplier lead times, occasional delays, and rare partial fills. Synthetic unit costs are illustrative only, not current market prices.

This dataset is useful for developing and testing a workflow in a controlled simulation. Model scores on it do not establish real-pharmacy performance. Real validation requires pharmacy POS and inventory records.

## Public context sources
- India's [National List of Essential Medicines 2022](https://cdsco.mohfw.gov.in/opencms/opencms/en/consumer/Essential-Medicines/).
- [Jan Aushadhi product list](https://janaushadhi.gov.in/product-portfolio/product-view-list).
- [HMIS state/month medicine stock dataset (FY 2021–22)](https://dataful.in/datasets/6188/).
- Government-reported Jan Aushadhi sales through FY 2025–26, in aggregate: [PIB release](https://www.pib.gov.in/PressReleasePage.aspx?PRID=2290392&lang=2&reg=48).

The sources inform medicine choices and broad context; they do not provide the generated pharmacy-level time series.
'''
(OUT/'README_pharmacy_stockout_dataset.md').write_text(readme,encoding='utf-8')
print(json.dumps(summary,indent=2))



