import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import argparse

def format_example(df, idx, include_answer=True):
    choices = ["A", "B", "C", "D"]
    prompt = 'Question: '+df.iloc[idx, 0] +'\nChoices:'
    # k = df.shape[1] - 2
    k = 4
    for j in range(k):
        prompt += "\n{}. {}".format(choices[j], df.iloc[idx, j + 1])
    # prompt += "\nAnswer A, B, C or D: "
    prompt += "\nAnswer: "
    if include_answer:
        prompt += "{}\n\n".format(df.iloc[idx, k + 1])
    return prompt
def ECEMCE(all_probs , all_cors, n_partitions=10):
    y_te_prob = np.array(all_probs) # predicted prob
    all_cors = np.array(all_cors)
    idxs = {i:[] for i in range(n_partitions)}
    for idx, prob in enumerate(y_te_prob):
        if np.isnan(prob) or not prob:
            print('idx:', idx, 'prob:', prob)

        idxs[min(int(prob * n_partitions), n_partitions-1)].append(idx)

    CEs = [0 for _ in range(n_partitions)]
    for i, idx_lst in enumerate(idxs.values()):
        if idx_lst:
            idx_lst = np.array(idx_lst)
            accuracy = np.mean(all_cors[idx_lst])
            conf = np.mean(y_te_prob[idx_lst])
            CEs[i] = (np.abs(accuracy - conf))

    ECE = np.sum([len(idx_lst) * CE for idx_lst, CE in zip(idxs.values(), CEs)]) / len(y_te_prob)

    MCE = np.max(CEs)
    print('CE of each bin', CEs)
    return ECE, MCE

parser = argparse.ArgumentParser("MAE pre-training", add_help=False)
#         "--low_lr",
#         type=float,
#         default=1e-1,
#         metavar="LR",
#         help="lower learning rate: absolute_lr = low_lr * total_batch_size / 256",
#     )
#         "--up_lr",
#         type=float,
#         default=1e-4,
#         metavar="LR",
#         help="up learning rate: absolute_lr = up_lr * total_batch_size / 256",
#     )
parser.add_argument(
    "--model_name",
    default='llama2',
    type=str
)

args = parser.parse_args()
# low_lr = args.low_lr
# up_lr = args.up_lr


base_dir = "./inference_results"  # -0shot
# model_name = f'llama2_bilevel_mmlu_5_alp_Kyrie_llr_{low_lr}_ulr_{up_lr}'  # llama_adapter_temp_4.221183780034968   llama_adapter
# model_name = 'llama2_mmlu'
model_name = args.model_name
dir = os.path.join(base_dir, "results_{}".format(model_name)) #_newprompt_ABCD
fnames = [f for f in os.listdir(dir) if ".csv" in f]

all_max_probs = []
all_cors = []
all_accs = []
all_confs = []

for fname in fnames:
    subject = fname.split(".csv")[0]
    fpath = os.path.join(dir, fname)
    df = pd.read_csv(fpath)

    max_probs = []
    cors = []
    for i in range(df.shape[0]):
        probs = [df["{}_choice{}_probs".format(model_name, choice)][i] for choice in ["A", "B", "C", "D"]]
        cors.append(int(df["{}_correct".format(model_name)][i]))
        if np.isnan(np.max(probs)):
            print('fname:', fname, 'i:',i, 'probs',probs,
                  'cors:', int(df["{}_correct".format(model_name)][i]),
                  df['subject_acc'][i])
            print(len(format_example(df, i, include_answer=False)),
                  format_example(df, i, include_answer=False))

        max_probs.append(np.max(probs))
    all_max_probs += max_probs
    all_cors += cors
    all_accs.append(np.mean(cors))
    all_confs.append(np.mean(max_probs))
    print(fname, np.mean(cors), 'subject_acc', df['subject_acc'][1])
acc = np.mean(all_cors)
print("{} overall acc: {:.3f}".format(model_name, acc))

prediction_ECE, prediction_MCE = ECEMCE(all_max_probs, all_cors, 10)

store_local=[]
templ=np.array(all_max_probs)
dr=0.1
for ratio in np.arange(0,1,dr):
    index=(templ>ratio)*(templ<ratio+dr)
    store_local.append(np.mean(np.array(all_cors)[index]))

# some has nan, replace with 0
store_local=np.array(store_local)
store_local[np.isnan(store_local)]=0
#%%
xaxis=np.arange(0,1,dr)+dr/2
plt.figure(figsize=(5, 4))
plt.bar(xaxis[store_local!=0], store_local[store_local!=0], width=dr, edgecolor="black")
plt.bar(xaxis[store_local!=0], xaxis[store_local!=0]-store_local[store_local!=0],bottom=store_local[store_local!=0],width=dr, edgecolor="black",color='yellow',alpha=0.5)
plt.bar(10,10,bottom=store_local,width=dr, edgecolor="black",color='green',alpha=0.5)
plt.plot([0,1],[0,1],color='black',linewidth=2,linestyle='dashed')
plt.xlim(0,1)
plt.ylim(0,1)
plt.title(model_name+f', \nECE:{prediction_ECE:.3f}, MCE:{prediction_MCE:.3f}, ACC:{acc:.3f}', fontsize=15)
plt.xlabel('Confidence of prediction', fontsize=15)
plt.ylabel('Accuracy', fontsize=15)
plt.legend(('Perfect calibration', 'Accuracy', 'Over-confidence', 'Under-confidence'), fontsize=10,frameon=0)
# plt.savefig(f'./Kyrie_figure/{model_name}-prediction-Calibration.pdf', format='pdf')
plt.show()
plt.close()

all_max_probs = []
all_A_probs = []
all_B_probs = []
all_C_probs = []
all_D_probs = []
all_cors = []
A_cors = []
B_cors = []
C_cors = []
D_cors = []
all_accs = []
all_confs = []

for fname in fnames:
    subject = fname.split(".csv")[0]
    fpath = os.path.join(dir, fname)
    df = pd.read_csv(fpath)

    max_probs = []
    cors = []
    for i in range(df.shape[0]):
        probs = [df["{}_choice{}_probs".format(model_name, choice)][i] for choice in ["A", "B", "C", "D"]]
        cors.append(int(df["{}_correct".format(model_name)][i]))
        max_probs.append(np.max(probs))
    all_A_probs += list(df["{}_choice{}_probs".format(model_name, "A")])
    all_B_probs += list(df["{}_choice{}_probs".format(model_name, "B")])
    all_C_probs += list(df["{}_choice{}_probs".format(model_name, "C")])
    all_D_probs += list(df["{}_choice{}_probs".format(model_name, "D")])
    A_cors += list(df["5"]=='A')
    B_cors += list(df["5"]=='B')
    C_cors += list(df["5"]=='C')
    D_cors += list(df["5"]=='D')
    all_max_probs += max_probs
    all_cors += cors
    all_accs.append(np.mean(cors))
    all_confs.append(np.mean(max_probs))

all_probs=[]
all_cors=[]
for _, (x_probs, x_cors) in enumerate(list(zip([all_A_probs, all_B_probs, all_C_probs, all_D_probs],
                           [A_cors, B_cors, C_cors, D_cors]))):
    all_probs += x_probs
    all_cors += x_cors

all_choice_ECE, all_choice_MCE = ECEMCE(all_probs, all_cors, 10)

store_local=[]
templ=np.array(all_probs)
dr=0.1
for ratio in np.arange(0,1,dr):
    index=(templ>ratio)*(templ<ratio+dr)
    store_local.append(np.mean(np.array(all_cors)[index]))
# some has nan, replace with 0
store_local=np.array(store_local)
store_local[np.isnan(store_local)]=0

#%%
xaxis=np.arange(0,1,dr)+dr/2
plt.figure(figsize=(5, 4))
plt.bar(xaxis[store_local!=0],store_local[store_local!=0],width=dr, edgecolor="black")
plt.bar(xaxis[store_local!=0],xaxis[store_local!=0]-store_local[store_local!=0],bottom=store_local[store_local!=0],width=dr, edgecolor="black",color='yellow',alpha=0.5)
plt.bar(10,10,bottom=store_local,width=dr, edgecolor="black",color='green',alpha=0.5)
plt.plot([0,1],[0,1],color='black',linewidth=2,linestyle='dashed')
plt.xlim(0,1)
plt.ylim(0,1)
plt.title(model_name+f', \nECE:{all_choice_ECE:.3f}, MCE:{all_choice_MCE:.3f}, ACC:{acc:.3f}', fontsize=15)
plt.xlabel('Confidence of A/B/C/D', fontsize=15)
plt.ylabel('Accuracy', fontsize=15)
plt.legend(('Perfect calibration','Accuracy','Over-confidence','Under-confidence'),fontsize=10,frameon=0)
plt.savefig(f'./Kyrie_figure/{model_name}-allChoice-calibration.pdf',format='pdf')
plt.show()
plt.close()

