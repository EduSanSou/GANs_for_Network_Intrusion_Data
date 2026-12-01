from sklearn.preprocessing import LabelEncoder
from imblearn.over_sampling import SMOTENC
from imblearn.under_sampling import RandomUnderSampler
from scipy.stats import norm
import sys, warnings
import pandas as pd
import numpy as np
from scipy.stats import entropy
from scipy.spatial.distance import jensenshannon
np.set_printoptions(threshold=sys.maxsize)
warnings.filterwarnings('ignore')

def get_data():
    data_folder = "../../Data/UNSW-NB15"

    #drop id feature
    train = pd.read_csv(data_folder+"/UNSW_NB15_testing-set.csv",usecols=range(1,45))

    le = LabelEncoder()
    le.fit(train.attack_cat)
    label_mapping = {l: i for i, l in enumerate(le.classes_)}

    train['attack_cat'] = le.transform(train.attack_cat)

    return train, label_mapping

### === main code === ###

#get train data and label mapping
train, label_mapping = get_data()
print("Label mapping:\n", label_mapping)
x_train, y_train = train.drop(["label","attack_cat"],axis=1), train.attack_cat.values

#filter out normal data points
#att_ind = np.where(y_train != label_mapping["Normal"])[0]
#x = x_train[data_cols].values[att_ind]
#y = y_train[att_ind]

#remove Normal netwok traffic from data
#del label_mapping["Normal"]

#assign features and labels
x = x_train.values
y = y_train

#assign probability density function for true distribution and its normalized array
#p = norm.pdf(np.float64(np.delete(x.T, [1,2,3], 0)))
#norm_p = p/p.sum(axis=1,keepdims=1)

#create up sampling strategy
a = {'Analysis':30000, 'Backdoor':30000, 'DoS':29331, 'Exploits':0, 'Fuzzers':0, 'Generic':0, 'Normal':0, 'Reconnaissance':0, 'Shellcode':8867, 'Worms':9870}
print("Number of samples to be added for each class:\n", a)
val, count = np.unique(y,return_counts =True)
current_gt = dict(zip(val , count))
print("Current number of samples for each class:\n", current_gt)
up_sampling_strategy = {label_mapping.get(j) : i+current_gt.get(label_mapping.get(j)) for j, i in a.items() if i > 0}
print("Up sampling strategy:\n", up_sampling_strategy)
print("Initial x shape:\n", x.shape)
print("Initial y shape:\n", y.shape)

#undersampling major classes
rus = RandomUnderSampler(sampling_strategy = {label_mapping["DoS"]:10000, label_mapping["Exploits"]:10000, label_mapping["Fuzzers"]:10000,label_mapping["Generic"]:10000,label_mapping["Normal"]:10000, label_mapping["Reconnaissance"]:10000},random_state=42)
x, y = rus.fit_resample(x,y)
print("x shape after undersampling:\n", x.shape)
print("y shape after undersampling:\n", y.shape)

#oversampling minor classes
smnc = SMOTENC(categorical_features = [1,2,3], sampling_strategy = up_sampling_strategy, random_state = 42, k_neighbors = 5)
new_trainx, new_y = smnc.fit_resample(x, y)
print("x shape after oversampling:\n", new_trainx.shape)
print("y shape after oversampling:\n", new_y.shape)

#assign probability density function for estimated distribution and its normalized array
q = norm.pdf(np.float64(np.delete(new_trainx.T, [1,2,3], 0)))
norm_q = q/q.sum(axis=1,keepdims=1)

#calculating KL divergence
#kl_p_q = np.sum(np.where(norm_p != 0, norm_p * np.log2(norm_p/norm_q), 0))
#print("KL Divergence value: ", kl_p_q)

#calculating jensen-shannon divergence
#m = np.sum([p,q],axis=0)
#m = m * 0.5
#norm_m = m/m.sum(axis=1,keepdims=1)
#kl_p_m = np.sum(np.where(norm_p != 0, norm_p * np.log2(norm_p/norm_m), 0))
#kl_q_m = np.sum(np.where(norm_q != 0, norm_q * np.log2(norm_q/norm_m), 0))
#js_p_q = 0.5*kl_p_m + 0.5*kl_q_m
#print("Jensen-Shannon Divergence value: ", js_p_q)

#remove categorical columns from original and generated data
x_num = np.delete(x, [1, 2, 3], axis=1)
new_x_num = np.delete(new_trainx, [1, 2, 3], axis=1)

#instantiate kl and js divergence arrays
kl_por_feature = []
js_por_feature = []

#calculating kl and js divergence for each feature
for col in range(x_num.shape[1]):
    orig = x_num[:, col]
    resamp = new_x_num[:, col]

    min_val = min(orig.min(), resamp.min())
    max_val = max(orig.max(), resamp.max())

    #check if feature is constant
    if min_val == max_val:
        kl_por_feature.append(0.0)
        js_por_feature.append(0.0)
        continue

    #use same bins limits for P and Q
    bins = np.linspace(min_val, max_val, 51)
    p_hist, _ = np.histogram(orig, bins=bins)
    q_hist, _ = np.histogram(resamp, bins=bins)
    #normalizing probability distributions
    p_dist = p_hist/p_hist.sum()
    q_dist = q_hist/q_hist.sum()

    #calculating KL divergence for base 2
    kl = entropy(p_dist, q_dist, base=2)

    #calculating JS divergence for base 2
    js_div = jensenshannon(p_dist, q_dist, base=2) ** 2

    kl_por_feature.append(kl)
    js_por_feature.append(js_div)

print("Average KL Divergence (bits):", np.mean(kl_por_feature))
print("Average JS Divergence (bits):", np.mean(js_por_feature))

#converting numpy array to pandas dataframe
new_trainx_dataframe = pd.DataFrame(new_trainx, columns = ['dur','proto','service','state','spkts','dpkts','sbytes','dbytes','rate','sttl','dttl','sload','dload','sloss','dloss','sinpkt','dinpkt','sjit','djit','swin','stcpb','dtcpb','dwin','tcprtt','synack','ackdat','smean','dmean','trans_depth','response_body_len','ct_srv_src','ct_state_ttl','ct_dst_ltm','ct_src_dport_ltm','ct_dst_sport_ltm','ct_dst_src_ltm','is_ftp_login','ct_ftp_cmd','ct_flw_http_mthd','ct_src_ltm','ct_srv_dst','is_sm_ips_ports'])
new_y_dataframe = pd.DataFrame(new_y, columns = ['attack_cat'])

#concatenating dataframes
new_concatenated_dataframe = pd.concat([new_trainx_dataframe, new_y_dataframe], axis=1)

#save data
with open("rus_generated_samples.txt","w") as e:
    print(x, file=e)

with open("smotenc_generated_samples.txt","w") as f:
    print(new_trainx_dataframe.to_string(), file=f)

with open("smotenc_generated_labels.txt","w") as g:
    print(new_y_dataframe.to_string(), file=g)

with open("smotenc_generated_samples_labels_concatenated.txt","w") as h:
    print(new_concatenated_dataframe.to_string(), file=h)
