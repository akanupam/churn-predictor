from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import mutual_info_score
from IPython.display import display
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.metrics import roc_curve
from sklearn.metrics import auc
from sklearn.model_selection import KFold
from sklearn.metrics import roc_auc_score
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

link = "https://raw.githubusercontent.com/akanupam/Datasets/refs/heads/main/WA_Fn-UseC_-Telco-Customer-Churn%20(1).csv"

data = pd.read_csv(link)

df = pd.DataFrame(data)

df.columns = df.columns.str.lower().str.replace(' ','_')
categorical_columns = list(df.dtypes[df.dtypes == 'object'].index)
for c in categorical_columns:
  df[c] = df[c].str.lower().str.replace(' ','_')


tc = pd.to_numeric(df.totalcharges, errors = 'coerce')

df.totalcharges = pd.to_numeric(df.totalcharges, errors = 'coerce')

df.totalcharges = df.totalcharges.fillna(0)


df.churn = (df.churn == 'yes').astype(int)

df.churn

"""
Setting up Validation Framework
"""


df_fulltrain, df_test = train_test_split(df, test_size = 0.2, random_state = 1)


df_train, df_val = train_test_split(df_fulltrain, test_size = 0.25, random_state=1)


df_train = df_train.reset_index(drop = True)
df_val = df_val.reset_index(drop = True)
df_test = df_train.reset_index(drop = True)

y_train = df_train.churn.values
y_val = df_val.churn.values
y_test = df_test.churn.values

del df_train['churn']
del df_val['churn']
del df_test['churn']

"""#Exploratory Data Analysis"""

df_fulltrain = df_fulltrain.reset_index(drop = True)

df_fulltrain.churn.value_counts(normalize=True)

global_churn_rate = df_fulltrain.churn.mean()

round(global_churn_rate,2)

numerical = ['tenure', 'monthlycharges', 'totalcharges']

df_fulltrain.columns

categorical = [ 'gender', 'seniorcitizen', 'partner', 'dependents',
       'phoneservice', 'multiplelines', 'internetservice',
       'onlinesecurity', 'onlinebackup', 'deviceprotection', 'techsupport',
       'streamingtv', 'streamingmovies', 'contract', 'paperlessbilling',
       'paymentmethod', ]


"""#Feature Importance"""

churn_female = df_fulltrain[df_fulltrain.gender=='female'].churn.mean()


churn_male = df_fulltrain[df_fulltrain.gender=='male'].churn.mean()


churn_no_partner = df_fulltrain[df_fulltrain.partner=='no'].churn.mean()


churn_with_partner = df_fulltrain[df_fulltrain.partner=='yes'].churn.mean()


global_churn = df_fulltrain.churn.mean()



for c in categorical:
  df_group = df_fulltrain.groupby(c).churn.agg(['mean','count'])
  df_group['diff'] = df_group['mean'] - global_churn
  df_group['risk'] = df_group['mean'] / global_churn
  

"""#Mutual Information

Mutual information - concept from information theory, it tells us how much we can learn about one variable if we know the value of another
"""





def mutual_info_churn(series):
  return mutual_info_score(df_fulltrain.churn,series)

mu_info = df_fulltrain[categorical].apply(mutual_info_churn)


"""#Correlation

"""

# df_fulltrain.tenure.max()

# df_fulltrain[numerical].corrwith(df_fulltrain.churn).abs()

# df_fulltrain[df_fulltrain.tenure <=2].churn.mean()

# df_fulltrain[(df_fulltrain.tenure > 2) & (df_fulltrain.tenure <=12)].churn.mean()

# df_fulltrain[df_fulltrain.tenure > 12].churn.mean()

# df_fulltrain[df_fulltrain.monthlycharges <= 20].churn.mean()

# df_fulltrain[(df_fulltrain.monthlycharges > 20) & (df_fulltrain.monthlycharges <= 50)].churn.mean()

# df_fulltrain[df_fulltrain.monthlycharges > 50].churn.mean()

"""#One hot coding"""


dv = DictVectorizer()
train_dict = df_train[categorical + numerical].to_dict(orient = 'records')

X_train = dv.fit_transform(train_dict)

val_dict = df_val[categorical + numerical].to_dict(orient = 'records')

X_val = dv.transform(val_dict)

"""#Training Logistic Regression with Scikit-Learn"""


model = LogisticRegression()
model.fit(X_train, y_train)

model.intercept_[0]

model.coef_[0].round(3)

y_pred = model.predict_proba(X_val)[:,1]

churn_decision = (y_pred >= 0.5)

# (y_val == churn_decision).mean()

df_pred = pd.DataFrame()
df_pred['probablity'] = y_pred
df_pred['prediction'] = churn_decision.astype(int)
df_pred['actual'] = y_val

df_pred['correct'] = df_pred.prediction == df_pred.actual

# df_pred.correct.mean()

churn_decision.astype(int)

"""#Model Interpretation"""

a = [1,2,3,4]
b = 'abcd'

dict(zip(a,b))

dict(zip(dv.get_feature_names_out(), model.coef_[0].round(3)))

small = ['contract','tenure','monthlycharges']

df_train[small].iloc[:10].to_dict(orient='records')

dicts_train_small = df_train[small].to_dict(orient = 'records')
dicts_val_small = df_val[small].to_dict(orient = 'records')

dv_small = DictVectorizer(sparse=False)
dv_small.fit(dicts_train_small)

dv_small.get_feature_names_out()

X_train_small = dv_small.transform(dicts_train_small)

model_small = LogisticRegression()
model_small.fit(X_train_small, y_train)

w0 = model_small.intercept_[0]
w0

w = model_small.coef_[0]
w.round(3)

dict(zip(dv_small.get_feature_names_out(), w.round(3)))

"""#Using the Model"""

dicts_full_train = df_fulltrain[categorical+numerical].to_dict(orient='records')

dv = DictVectorizer(sparse=False)
X_full_train = dv.fit_transform(dicts_full_train)

y_full_train = df_fulltrain.churn.values

model = LogisticRegression()
model.fit(X_full_train,y_full_train)

dicts_test = df_test[categorical+numerical].to_dict(orient='records')

X_test = dv.transform(dicts_test)

y_pred = model.predict_proba(X_val)[:,1]

churn_decision = (y_pred >= 0.5)

# (churn_decision == y_val).mean()

small_subset = ['contract', 'tenure', 'totalcharges']
train_dict_small = df_train[small_subset].to_dict(orient='records')
dv_small = DictVectorizer(sparse=False)
dv_small.fit(train_dict_small)

X_small_train = dv_small.transform(train_dict_small)

model_small = LogisticRegression(solver='liblinear', random_state=1)
model_small.fit(X_small_train, y_train)

val_dict_small = df_val[small_subset].to_dict(orient='records')
X_small_val = dv_small.transform(val_dict_small)

y_pred_small = model_small.predict_proba(X_small_val)[:, 1]

"""#Accuracy Score"""


accuracy_score(y_val, y_pred >= 0.5)

thresholds = np.linspace(0,1,11)
# thresholds

thresholds = np.linspace(0,1,21)

accuracies = []
for t in thresholds:
  acc= accuracy_score(y_val, y_pred >= t)
  accuracies.append(acc)
  # print('%0.2f %0.3f' %(t,acc))

plt.figure(figsize=(6,4))

plt.plot(thresholds,accuracies,color='black')
plt.title('Threshold vs Accuracy')
plt.xlabel('Threshold')
plt.ylabel('Accuracy')
plt.xticks(np.linspace(0,1,11))

# plt.show()

churn_small = y_pred_small >= 0.5
(churn_small == y_val).mean()

# accuracy_score(y_val, churn_small)

size_val = len(y_val)
baseline = np.repeat(False, size_val)
baseline

# accuracy_score(baseline,y_val)

"""#Confusion Tables

"""

true_positive = ((y_pred>=0.5) & (y_val==1)).sum()
true_negative = ((y_pred<0.5) & (y_val==0)).sum()
false_positive = ((y_pred>=0.5) & (y_val==0)).sum()
false_negative = ((y_pred<0.5) & (y_val==1)).sum()

confusion_table = np.array(
    [[true_negative, false_positive],
     [false_negative,true_positive]
     ]
)
confusion_table

# (confusion_table/confusion_table.sum()).round(2)

"""#Precision & Recall"""

precision = true_positive/(true_positive + false_positive)
recall = true_positive/(true_positive+false_negative)
# precision, recall

"""#ROC and AUC"""

scores = []

thresholds = np.linspace(0, 1, 101)

for t in thresholds: #B
    tp = ((y_pred >= t) & (y_val == 1)).sum()
    fp = ((y_pred >= t) & (y_val == 0)).sum()
    fn = ((y_pred < t) & (y_val == 1)).sum()
    tn = ((y_pred < t) & (y_val == 0)).sum()
    scores.append((t, tp, fp, fn, tn))

df_scores = pd.DataFrame(scores)
df_scores.columns = ['threshold', 'tp', 'fp', 'fn', 'tn']

# df_scores[::10]

df_scores['tpr'] = df_scores.tp / (df_scores.tp + df_scores.fn)
df_scores['fpr'] = df_scores.fp / (df_scores.fp + df_scores.tn)

# df_scores[::10]

plt.figure(figsize=(6, 4))

plt.plot(df_scores.threshold, df_scores.tpr, color='black', linestyle='solid', label='TPR')
plt.plot(df_scores.threshold, df_scores.fpr, color='black', linestyle='dashed', label='FPR')
# plt.legend()

plt.xticks(np.linspace(0, 1, 11))
plt.yticks(np.linspace(0, 1, 11))

plt.xlabel('Thresholds')
plt.title('TPR and FPR')

# plt.savefig('04_fpr_tpr_plot.svg')

# plt.show()

def tpr_fpr_dataframe(y_val, y_pred):
    scores = []

    thresholds = np.linspace(0, 1, 101)

    for t in thresholds:
        tp = ((y_pred >= t) & (y_val == 1)).sum()
        fp = ((y_pred >= t) & (y_val == 0)).sum()
        fn = ((y_pred < t) & (y_val == 1)).sum()
        tn = ((y_pred < t) & (y_val == 0)).sum()

        scores.append((t, tp, fp, fn, tn))

    df_scores = pd.DataFrame(scores)
    df_scores.columns = ['threshold', 'tp', 'fp', 'fn', 'tn']

    df_scores['tpr'] = df_scores.tp / (df_scores.tp + df_scores.fn)
    df_scores['fpr'] = df_scores.fp / (df_scores.fp + df_scores.tn)

    return df_scores

np.random.seed(1)
y_rand = np.random.uniform(0, 1, size=len(y_val))
df_rand = tpr_fpr_dataframe(y_val, y_rand)
df_rand[::10]

plt.figure(figsize=(6, 4))

plt.plot(df_rand.threshold, df_rand.tpr, color='black', linestyle='solid', label='TPR')
plt.plot(df_rand.threshold, df_rand.fpr, color='black', linestyle='dashed', label='FPR')
# plt.legend()

plt.xticks(np.linspace(0, 1, 11))
plt.yticks(np.linspace(0, 1, 11))

plt.xlabel('Thresholds')
plt.title('TPR and FPR for the random model')

#plt.savefig('04_fpr_tpr_plot_random.svg')

# plt.show()

num_neg = (y_val == 0).sum()
num_pos = (y_val == 1).sum()

y_ideal = np.repeat([0, 1], [num_neg, num_pos])
y_pred_ideal = np.linspace(0, 1, num_neg + num_pos)

df_ideal = tpr_fpr_dataframe(y_ideal, y_pred_ideal)
df_ideal[::10]

plt.figure(figsize=(6, 4))

plt.plot(df_ideal.threshold, df_ideal.tpr, color='black', linestyle='solid', label='TPR')
plt.plot(df_ideal.threshold, df_ideal.fpr, color='black', linestyle='dashed', label='FPR')
# plt.legend()

plt.xticks(np.linspace(0, 1, 11))
plt.yticks(np.linspace(0, 1, 11))

plt.vlines(1 - y_val.mean(), -1, 2, linewidth=0.5, linestyle='dashed', color='grey')
plt.ylim(-0.03, 1.03)

plt.xlabel('Thresholds')
plt.title('TPR and FPR for the ideal model')

# plt.savefig('04_fpr_tpr_plot_ideal.svg')

# plt.show()

plt.figure(figsize=(5, 5))

plt.plot(df_scores.fpr, df_scores.tpr, color='black', label='Model')
plt.plot(df_rand.fpr, df_rand.tpr, color='black', lw=1,
         linestyle='dashed', alpha=0.5, label='Random')
plt.plot(df_ideal.fpr, df_ideal.tpr, color='black', lw=0.5,
         linestyle='solid', alpha=0.5, label='Ideal')

# plt.legend()

plt.xlim([-0.02, 1.02])
plt.ylim([-0.02, 1.02])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')

plt.title('ROC curve')

# plt.savefig('04_roc_curve_with_baselines.svg')

# plt.show()

plt.figure(figsize=(5, 5))

plt.plot(df_scores.fpr, df_scores.tpr, color='black')
plt.plot([0, 1], [0, 1], color='black', lw=0.7, linestyle='dashed', alpha=0.5)

plt.xlim([-0.02, 1.02])
plt.ylim([-0.02, 1.02])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')

plt.title('ROC curve')

# plt.savefig('04_roc_curve.svg')

# plt.show()



fpr, tpr, thresholds = roc_curve(y_val, y_pred)

plt.figure(figsize=(5, 5))

plt.plot(fpr, tpr, color='black')
plt.plot([0, 1], [0, 1], color='black', lw=0.7, linestyle='dashed', alpha=0.5)

plt.xlim([-0.02, 1.02])
plt.ylim([-0.02, 1.02])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')

plt.title('ROC curve')

# plt.show()



"""#K-fold Cross Validation"""

def train(df, y):
    cat = df[categorical + numerical].to_dict(orient='records')

    dv = DictVectorizer(sparse=False)
    dv.fit(cat)

    X = dv.transform(cat)

    model = LogisticRegression(solver='liblinear')
    model.fit(X, y)

    return dv, model


def predict(df, dv, model):
    cat = df[categorical + numerical].to_dict(orient='records')

    X = dv.transform(cat)

    y_pred = model.predict_proba(X)[:, 1]

    return y_pred




kfold = KFold(n_splits=10, shuffle=True, random_state=1)


aucs = []

for train_idx, val_idx in kfold.split(df_fulltrain):
    df_train = df_fulltrain.iloc[train_idx]
    y_train = df_train.churn.values

    df_val = df_fulltrain.iloc[val_idx]
    y_val = df_val.churn.values

    dv, model = train(df_train, y_train)
    y_pred = predict(df_val, dv, model)

    rocauc = roc_auc_score(y_val, y_pred)
    aucs.append(rocauc)

np.array(aucs).round(3)

print('auc = %0.3f ± %0.3f' % (np.mean(aucs), np.std(aucs)))

def train(df, y, C=1.0):
    cat = df[categorical + numerical].to_dict(orient='records')

    dv = DictVectorizer(sparse=False)
    dv.fit(cat)

    X = dv.transform(cat)

    model = LogisticRegression(solver='liblinear', C=C)
    model.fit(X, y)

    return dv, model

nfolds = 5
kfold = KFold(n_splits=nfolds, shuffle=True, random_state=1)

for C in [0.001, 0.01, 0.1, 0.5, 1, 10]:
    aucs = []

    for train_idx, val_idx in kfold.split(df_fulltrain):
        df_train = df_fulltrain.iloc[train_idx]
        df_val = df_fulltrain.iloc[val_idx]

        y_train = df_train.churn.values
        y_val = df_val.churn.values

        dv, model = train(df_train, y_train, C=C)
        y_pred = predict(df_val, dv, model)

        auc = roc_auc_score(y_val, y_pred)
        aucs.append(auc)

    # print('C=%s, auc = %0.3f ± %0.3f' % (C, np.mean(aucs), np.std(aucs)))

df_test.info()

y_train = df_fulltrain.churn.values
# y_test = df_test.churn.values
C= 1.0
n_splits = 5
dv, model = train(df_fulltrain, y_train, C)
y_pred = predict(df_test, dv, model)

auc = roc_auc_score(y_test, y_pred)
print('auc = %.3f' % auc)

"""#Saving the Model

"""

import pickle

output_file = f'model_C={C}.bin'
output_file

with open(output_file, 'wb') as f_out:
  pickle.dump((dv,model), f_out)

print(f"model saved to {output_file}")


"""#Loading the model1"""

model_file = 'model_C=1.0.bin'

with open(model_file, 'rb') as f_in:
  dv,model = pickle.load(f_in)

print(dv,model)


