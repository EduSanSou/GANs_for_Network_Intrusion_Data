import numpy as np
import pandas as pd
import os
import tensorflow as tf
import sys

from utils import preprocessing
from utils import utils

from models import cgan
import models.classifiers as clfrs
np.set_printoptions(threshold=sys.maxsize)

from scipy.stats import entropy
from scipy.spatial.distance import jensenshannon
from sklearn.preprocessing import RobustScaler

def main(arguments):
    #Load data & preprocess
    print("Loading data [Started]")
    train,test, label_mapping = preprocessing.get_data()
    
    #drop less important XG-Boost score features
    train = train.drop(columns=["dur","rate","dttl","sload","dload","dloss","sinpkt","dinpkt","sjit","djit","stcpb","dtcpb","dwin","ackdat","response_body_len","ct_srv_src","ct_dst_ltm","ct_src_dport_ltm","is_ftp_login","ct_ftp_cmd","ct_flw_http_mthd","ct_src_ltm","is_sm_ips_ports"], axis=1)
    data_cols = list(train.drop(["label","attack_cat"],axis=1).columns)
    
    #train = utils.normalize_data(train,data_cols)
    #test = utils.normalize_data(test,data_cols)
    #train , test = preprocessing.preprocess(train,test,data_cols,"Robust",True)

    x_train,y_train = train.drop(["label","attack_cat"],axis=1),train.attack_cat.values
    #x_test , y_test =  test.drop(["label","attack_cat"],axis=1),test.attack_cat.values
    train,test = None, None

    data_cols = list(x_train.columns)

    #filter out normal data points
    #att_ind = np.where(y_train != label_mapping["Normal"])[0]
    #for_test = np.where(y_test != label_mapping["Normal"])[0]

    #del label_mapping["Normal"] #remove Normal netwok traffic from data
    #x = x_train[data_cols].values[att_ind]
    #y = y_train[att_ind]

    #filter in class data points
    att_ind = np.where(y_train == label_mapping["Shellcode"])[0]
    x = x_train[data_cols].values[att_ind]
    y = y_train[att_ind]
    print("Vetor de classes codificadas:\n", y)

    # train Ml classifiers
    #print("Training classifiers : [Started]")
    #clfrs.DISPLAY_PERFOMANCE = False
    #randf = clfrs.random_forest(x, y, x_test[data_cols].values[for_test], y_test[for_test],label_mapping)
    #nn = clfrs.neural_network(x, y, x_test[data_cols].values[for_test], y_test[for_test],label_mapping,True)
    #deci = clfrs.decision_tree(x, y, x_test[data_cols].values[for_test], y_test[for_test],label_mapping)
    #svmclf = clfrs.svm(x, y, x_test[data_cols].values[for_test], y_test[for_test],label_mapping,True)
    #print("Training classifiers : [Finised]")

    #utils.save_classifiers([randf,nn,deci,svmclf])
    #print("Classifiers save to disk : [SUCCESSFUL]")

    x_not_scaled = np.copy(x)
    scaler = RobustScaler(quantile_range=(0.1, 99.9))
    x = scaler.fit_transform(x)

    #Define, Train & Save GAN
    print("GAN Training Starting ....")
    model = cgan.CGAN(arguments,x,y.reshape(-1,1))
    model.train()
    model.dump_to_file()
    print("GAN Training Finised!")

    #Plot GAN training logs
    gan_path = f"./logs/CGAN_{model.gan_name}.pickle"
    utils.plot_training_summary(gan_path,'./imgs')

    #Generate new samples and save
    # {'Analysis': 0, 'Backdoor': 1, 'DoS': 2, 'Exploits': 3, 'Fuzzers': 4, 'Generic': 5, 'Normal': 6, 'Reconnaissance': 7, 'Shellcode': 8, 'Worms': 9}
    #labels = np.array([9,9,9,9,9,9,9,9,9,9])
    labels = np.copy(y)
    n = len(labels)
    rand_noise_dim = 32
    noise = np.random.normal(0,1,(n,rand_noise_dim))
    filepath = 'trained_generators/gen.h5'
    model = tf.keras.models.load_model(filepath)
    #with open("gan_generated_samples.txt","w") as e:
        #print(model.predict([noise,labels]), file=e)
    new_x = model.predict([noise,labels])
    new_x = scaler.inverse_transform(new_x[:,0:19])

    with open("gan_generated_samples.txt","w") as e:
        print(new_x, file=e)

    #print("Cinco primeiras amostras originais:\n", x[0:5,:])
    print("Cinco primeiras amostras originais:\n", x_not_scaled[0:5,:])
    print("Cinco primeiras amostras geradas:\n", new_x[0:5,:])

    #instantiate kl and js divergence arrays
    kl_por_feature = []
    js_por_feature = []

    #calculating kl and js divergence for each feature
    #for col in range(x.shape[1]):
    for col in range(x_not_scaled.shape[1]):
        #orig = x[:, col]
        orig = x_not_scaled[:,col]
        resamp = new_x[:, col]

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

    print("Vetor de divergencia KL:\n", kl_por_feature)
    print("Vetor de divergencia JS:\n", js_por_feature)
    print("Average KL Divergence (bits):", np.mean(kl_por_feature))
    print("Average JS Divergence (bits):", np.mean(js_por_feature))

if __name__ == '__main__':
    gan_params = [32, 4, 2000, 128, 1, 1, 'relu', 'sgd', 0.0005, 27]
    main(gan_params)
