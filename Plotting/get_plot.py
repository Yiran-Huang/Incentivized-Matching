from plot_function import *
import os
base_dir = os.path.dirname(os.path.dirname(__file__))
num_bar = 20

#---------------------------------------------------------------
filename=base_dir+"/vsUCB/result"+'/simplified_yelp0.pkl'
print("-"*num_bar,"vsUCB: simplified Yelp","-"*num_bar)
if os.path.isfile(filename):
    methodnameall=["I-UCB","UCB","Full Oracle"]
    with open(filename, 'rb') as f:
        outall = pickle.load(f)
    plt.figure(figsize=(14,4))
    get_plot(outall=outall,methodnameall=methodnameall,oracleloc=-1,need_std=False,criuse=[2,3],need_regret=[True,False])
    plt.show()
else:
    print("No Data")

#---------------------------------------------------------------
filename=base_dir+"/vsUCB/result"+'/IUCBvsUCB0.pkl'
print("-"*num_bar,"vsUCB: IUCB vs UCB","-"*num_bar)
if os.path.isfile(filename):
    methodnameall = ["I-UCB", "UCB" + r"$_{+c,+r}$",
                     "I-UCB" + r"$_{-c}$", "UCB" + r"$_{+r}$",
                     "I-UCB" + r"$_{-r}$", "UCB" + r"$_{+c}$",
                     "I-UCB" + r"$_{-c,-r}$", "UCB",
                     "Oracle+truncate", "Oracle"]
    with open(filename, 'rb') as f:
        outall = pickle.load(f)
    plt.figure(figsize=(14,4))
    get_plot(outall=outall,methodnameall=methodnameall,need_std=False,criuse=[1, 2], need_regret=True)
    plt.show()
else:
    print("No Data")

#---------------------------------------------------------------
filename=base_dir+"/vsUCB/result"+'/IUCBvsUCB_quantile0.pkl'
print("-"*num_bar,"vsUCB: IUCB vs UCB in quantile","-"*num_bar)
if os.path.isfile(filename):
    methodnameall = ["I-UCB", "UCB" + r"$_{+c,+r}$",
                     "I-UCB" + r"$_{-c}$", "UCB" + r"$_{+r}$",
                     "I-UCB" + r"$_{-r}$", "UCB" + r"$_{+c}$",
                     "I-UCB" + r"$_{-c,-r}$", "UCB",
                     "Ora+truncate", "Oracle"]
    with open(filename, 'rb') as f:
        outall = pickle.load(f)
    plt.figure(figsize=(14,4))
    plot_quantile(outall=outall, methodnameall=methodnameall,
                  qquse=[0.90, 0.95], methodloc=[0, 1, 4, 5], useregret=True,ylimu=[590], yliml=[0])
    plt.show()
else:
    print("No Data")

#---------------------------------------------------------------
filename=base_dir+"/Simulation/result"+'/result0.pkl'
print("-"*num_bar,"Ablation of components of I-UCB: Higher trust dcrement","-"*num_bar)
if os.path.isfile(filename):
    methodnameall = ["I-UCB", "I-UCB" + r"$_{-c}$", "I-UCB" + r"$_{-r}$", "I-UCB" + r"$_{-c,-r}$", "Oracle+truncate",
                     "Oracle"]
    with open(filename, 'rb') as f:
        outall = pickle.load(f)
    plt.figure(figsize=(14, 4))
    get_plot(outall=outall, methodnameall=methodnameall, need_std=False, criuse=[1, 2], need_regret=True)
    plt.show()
else:
    print("No Data")

#---------------------------------------------------------------
filename=base_dir+"/Simulation/result"+'/result1.pkl'
print("-"*num_bar,"Ablation of components of I-UCB: Lower trust dcrement","-"*num_bar)
if os.path.isfile(filename):
    methodnameall = ["I-UCB", "I-UCB" + r"$_{-c}$", "I-UCB" + r"$_{-r}$", "I-UCB" + r"$_{-c,-r}$", "Oracle+truncate",
                     "Oracle"]
    with open(filename, 'rb') as f:
        outall = pickle.load(f)
    plt.figure(figsize=(14, 4))
    get_plot(outall=outall, methodnameall=methodnameall, need_std=False, criuse=[1, 2], need_regret=True)
    plt.show()
else:
    print("No Data")

#---------------------------------------------------------------
filename=base_dir+"/Journal/result"+'/result0.pkl'
print("-"*num_bar,"Journal","-"*num_bar)
if os.path.isfile(filename):
    methodnameall = ["I-UCB", "I-UCB" + r"$_{-c}$", "I-UCB" + r"$_{-r}$", "I-UCB" + r"$_{-c,-r}$", "Oracle+truncate",
                     "Oracle"]
    with open(filename, 'rb') as f:
        outall = pickle.load(f)
    plt.figure(figsize=(14, 4))
    get_plot(outall=outall, methodnameall=methodnameall, need_std=False, criuse=[1, 2], need_regret=True)
    plt.show()
else:
    print("No Data")

#---------------------------------------------------------------
filename=base_dir+"/Yelp/result"+'/result0.pkl'
print("-"*num_bar,"Yelp","-"*num_bar)
if os.path.isfile(filename):
    methodnameall = ["I-UCB", "I-UCB" + r"$_{-c}$", "I-UCB" + r"$_{-r}$", "I-UCB" + r"$_{-c,-r}$", "Oracle+truncate",
                     "Oracle"]
    with open(filename, 'rb') as f:
        outall = pickle.load(f)
    plt.figure(figsize=(14, 4))
    get_plot(outall=outall, methodnameall=methodnameall, need_std=False, criuse=[1, 2], need_regret=True)
    plt.show()
else:
    print("No Data")


#---------------------------------------------------------------
filename=base_dir+"/Cold_start/result"+'/coldstart.pkl'
print("-"*num_bar,"Cold Start","-"*num_bar)
if os.path.isfile(filename):
    methodnameall=["I-UCB","I-UCB"+r"$_{-c}$","I-UCB"+r"$_{-r}$","I-UCB"+r"$_{-c,-r}$",
                   "Oracle+truncate","Oracle"]
    with open(filename, 'rb') as f:
        outall = pickle.load(f)
    plt.figure(figsize=(14, 4))
    plt.subplot(1, 2, 1)
    plot_coldstart(outall[0], methodnameall)
    plt.title(r"$T=100$")
    plt.subplot(1, 2, 2)
    plot_coldstart(outall[1], methodnameall)
    plt.title(r"$T=1000$")
    plt.show()
else:
    print("No Data")
