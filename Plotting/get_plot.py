from plot_function import *
import os
base_dir = os.path.dirname(os.path.dirname(__file__))
num_bar = 20

#---------------------------------------------------------------
filename=base_dir+"/vsUCB/result"+'/simplified_yelp0.pkl'
print("-"*num_bar,"vsUCB: simplified Yelp","-"*num_bar)
if os.path.isfile(filename):
    methodnameall=["I-UCB","UCB","Oracle"]
    with open(filename, 'rb') as f:
        outall = pickle.load(f)
    plt.figure(figsize=(14,4))
    get_plot(outall=outall,methodnameall=methodnameall,oracleloc=-1,need_std=False,criuse=[2,3],need_regret=[True,False])
    plt.gcf().canvas.manager.set_window_title("Simplified Restaurant")
    plt.show()
else:
    print("No Data")

#---------------------------------------------------------------
filename=base_dir+"/vsUCB/result"+'/IUCBvsUCB0.pkl'
print("-"*num_bar,"vsUCB: IUCB vs UCB","-"*num_bar)
if os.path.isfile(filename):
    methodnameall = ["I-UCB", "UCB" + r"$_{+ap}$",
                     "I-UCB" + r"$_{-a}$", "UCB" + r"$_{+p}$",
                     "I-UCB" + r"$_{-p}$", "UCB" + r"$_{+a}$",
                     "I-UCB" + r"$_{-ap}$", "UCB",
                     "Oracle", "Partial Oracle"]
    with open(filename, 'rb') as f:
        outall = pickle.load(f)
    plt.figure(figsize=(14,4))
    get_plot(outall=outall,methodnameall=methodnameall,need_std=False,criuse=[1, 2], need_regret=True)
    plt.gcf().canvas.manager.set_window_title("vs UCB")
    plt.show()
else:
    print("No Data")

#---------------------------------------------------------------
filename=base_dir+"/vsUCB/result"+'/IUCBvsUCB_quantile0.pkl'
print("-"*num_bar,"vsUCB: IUCB vs UCB in quantile","-"*num_bar)
if os.path.isfile(filename):
    methodnameall = ["I-UCB", "UCB" + r"$_{+ap}$",
                     "I-UCB" + r"$_{-a}$", "UCB" + r"$_{+p}$",
                     "I-UCB" + r"$_{-p}$", "UCB" + r"$_{+a}$",
                     "I-UCB" + r"$_{-ap}$", "UCB",
                     "Oracle", "Partial Oracle"]
    with open(filename, 'rb') as f:
        outall = pickle.load(f)
    plt.figure(figsize=(14,4))
    plot_quantile(outall=outall, methodnameall=methodnameall,
                  qquse=[0.90, 0.95], methodloc=[0, 1, 4, 5], useregret=True,ylimu=[590], yliml=[0])
    plt.gcf().canvas.manager.set_window_title("vs UCB quantile")
    plt.show()
else:
    print("No Data")

#---------------------------------------------------------------
filename=base_dir+"/Simulation/result"+'/result0.pkl'
print("-"*num_bar,"Ablation of components of I-UCB: Higher trust decrement","-"*num_bar)
if os.path.isfile(filename):
    methodnameall = ["I-UCB", "I-UCB" + r"$_{-a}$", "I-UCB" + r"$_{-p}$", "I-UCB" + r"$_{-ap}$",
                     "Oracle","Partial Oracle"]
    with open(filename, 'rb') as f:
        outall = pickle.load(f)
    plt.figure(figsize=(14, 4))
    get_plot(outall=outall, methodnameall=methodnameall, need_std=False, criuse=[1, 2], need_regret=True)
    plt.gcf().canvas.manager.set_window_title("Simulation (high trust decrement)")
    plt.show()
else:
    print("No Data")

#---------------------------------------------------------------
filename=base_dir+"/Simulation/result"+'/result1.pkl'
print("-"*num_bar,"Ablation of components of I-UCB: Lower trust decrement","-"*num_bar)
if os.path.isfile(filename):
    methodnameall = ["I-UCB", "I-UCB" + r"$_{-a}$", "I-UCB" + r"$_{-p}$", "I-UCB" + r"$_{-ap}$",
                     "Oracle", "Partial Oracle"]
    with open(filename, 'rb') as f:
        outall = pickle.load(f)
    plt.figure(figsize=(14, 4))
    get_plot(outall=outall, methodnameall=methodnameall, need_std=False, criuse=[1, 2], need_regret=True)
    plt.gcf().canvas.manager.set_window_title("Simulation (low trust decrement)")
    plt.show()
else:
    print("No Data")

#---------------------------------------------------------------
filename=base_dir+"/Journal/result"+'/result0.pkl'
print("-"*num_bar,"Journal","-"*num_bar)
if os.path.isfile(filename):
    methodnameall = ["I-UCB", "I-UCB" + r"$_{-a}$", "I-UCB" + r"$_{-p}$", "I-UCB" + r"$_{-ap}$",
                     "Oracle", "Partial Oracle"]
    with open(filename, 'rb') as f:
        outall = pickle.load(f)
    plt.figure(figsize=(14, 4))
    get_plot(outall=outall, methodnameall=methodnameall, need_std=False, criuse=[1, 2], need_regret=True)
    plt.gcf().canvas.manager.set_window_title("Journal")
    plt.show()
else:
    print("No Data")

#---------------------------------------------------------------
filename=base_dir+"/Yelp/result"+'/result0.pkl'
print("-"*num_bar,"Yelp","-"*num_bar)
if os.path.isfile(filename):
    methodnameall = ["I-UCB", "I-UCB" + r"$_{-a}$", "I-UCB" + r"$_{-p}$", "I-UCB" + r"$_{-ap}$",
                     "Oracle", "Partial Oracle"]
    with open(filename, 'rb') as f:
        outall = pickle.load(f)
    plt.figure(figsize=(14, 4))
    get_plot(outall=outall, methodnameall=methodnameall, need_std=False, criuse=[1, 2], need_regret=True)
    plt.gcf().canvas.manager.set_window_title("Restaurant")
    plt.show()
else:
    print("No Data")

#---------------------------------------------------------------
methodnameall = ["I-UCB", "I-UCB" + r"$_{-a}$", "I-UCB" + r"$_{-p}$", "I-UCB" + r"$_{-ap}$",
                     "Oracle", "Partial Oracle"]
print("-"*num_bar,"Trajectories","-"*num_bar)
flag = True
filenamelist = []
filenamelist.append(base_dir+"/Simulation/result"+'/result1.pkl')
filenamelist.append(base_dir+"/Simulation/result"+'/result0.pkl')
filenamelist.append(base_dir+"/Journal/result"+'/result0.pkl')
filenamelist.append(base_dir + "/Yelp/result" + '/result0.pkl')
names = ["Simulation 1 (Less Trust Decrement)",
         "Simulation 1 (High Trust Decrement)",
         "Journal Recommendation",
         "Restaurant Recommendation"]
for i in range(4):
    flag = (flag and os.path.isfile(filenamelist[i]))
if flag:
    plt.figure(figsize=(20, 4))
    for i in range(4):
        with open(filenamelist[i], 'rb') as f:
            outall = pickle.load(f)
        plt.subplot(1, 4, i+1)
        trjectory(outall=outall, methodnameall=methodnameall, titlename="Simulation 1 (Less Trust Decrement)",
                 reward_use_regret=False, needylab=True)
    plt.gcf().canvas.manager.set_window_title("Trajectories")
    plt.show()
else:
    print("No Data")


#---------------------------------------------------------------
filename=base_dir+"/Cold_start/result"+'/coldstart.pkl'
print("-"*num_bar,"Cold Start","-"*num_bar)
if os.path.isfile(filename):
    methodnameall = ["I-UCB", "I-UCB" + r"$_{-a}$", "I-UCB" + r"$_{-p}$", "I-UCB" + r"$_{-ap}$",
                     "Oracle", "Partial Oracle"]
    with open(filename, 'rb') as f:
        outall = pickle.load(f)
    plt.figure(figsize=(14, 4))
    plt.subplot(1, 2, 1)
    plot_coldstart(outall[0], methodnameall)
    plt.title(r"$T=100$")
    plt.subplot(1, 2, 2)
    plot_coldstart(outall[1], methodnameall)
    plt.title(r"$T=1000$")
    plt.gcf().canvas.manager.set_window_title("Cold Start")
    plt.show()
else:
    print("No Data")


#---------------------------------------------------------------
filenamelist = []
for i in range(4):
    filenamelist.append(base_dir+"/non_linear/result"+'/result'+str(i)+'.pkl')
print("-"*num_bar,"Model Misspecification","-"*num_bar)
flag = True
for i in range(4):
    flag = (flag and os.path.isfile(filenamelist[i]))
if flag:
    methodnameall = ["I-UCB", "I-UCB" + r"$_{-a}$", "I-UCB" + r"$_{-p}$", "I-UCB" + r"$_{-ap}$", "Oracle",
                     "Partial Oracle"]
    plt.figure(figsize=(14, 8))
    for i in range(4):
        with open(filenamelist[i], 'rb') as f:
            outall = pickle.load(f)
        plt.subplot(2,2, i+1)
        get_plot_nonlinear(outall=outall, methodnameall=methodnameall)
    plt.gcf().canvas.manager.set_window_title("Model Misspecification")
    plt.show()
else:
    print("No Data")


#---------------------------------------------------------------
filenamelist = []
quotarange = 10
for i in range(quotarange):
    filenamelist.append(base_dir+"/Quota_sensitivity/result"+'/result'+str(i)+'.pkl')
print("-"*num_bar,"Quota sensitivity","-"*num_bar)
flag = True
for i in range(quotarange):
    flag = (flag and os.path.isfile(filenamelist[i]))
if flag:

    with open(filenamelist[0], 'rb') as f:
        outall = pickle.load(f)
    methodnameall = ["I-UCB", "I-UCB" + r"$_{-a}$", "I-UCB" + r"$_{-p}$", "I-UCB" + r"$_{-ap}$", "Oracle",
                     "Partial Oracle"]
    rewardall = torch.zeros(quotarange, len(outall), len(outall[0]), len(outall[0][0][0]))
    activeall = torch.zeros(quotarange, len(outall), len(outall[0]), len(outall[0][0][0]))
    for quotanum in range(quotarange):
        numlist = [quotanum]
        outall = []
        for i in numlist:
            with open(filenamelist[i], 'rb') as f:
                temp = pickle.load(f)
                outall = outall + temp

        criind = 2
        for loop in range(len(outall)):
            for methodind in range(len(outall[0])):
                rewardall[quotanum, loop, methodind] = outall[loop][methodind][2]
                activeall[quotanum, loop, methodind] = outall[loop][methodind][3]

    metric_reward = rewardall.sum(dim=3) / rewardall.sum(dim=3)[:, :, [-1]]
    metric_active = activeall[:, :, :, -1] / activeall[:, :, [-1], -1]

    stdco = 0
    coloruse = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
    linestyleuse = ['-', '--', '-.', ':', (0, (5, 1)),
                    (0, (3, 5, 1, 5)), (0, (1, 1)), (0, (2, 2)), (0, (3, 1, 1, 1))]
    plt.figure(figsize=(14, 4))
    plt.subplot(1, 2, 1)
    for count0 in range(4):
        xvalue = torch.arange(quotarange) + 1
        mvalue = metric_reward.mean(dim=1)[:, count0]
        stdvalue = metric_reward.std(dim=1)[:, count0]
        lvalue, uvalue = bootstrap_mean_curve_CI(metric_reward[:, :, count0].t())
        plt.plot(xvalue, mvalue, color=coloruse[count0], linestyle=linestyleuse[count0],
                 label=methodnameall[count0], linewidth=3)
        plt.scatter(xvalue, mvalue, color=coloruse[count0])
        if stdco > 1e-5:
            plt.fill_between(xvalue, lvalue, uvalue, color=coloruse[count0], alpha=0.3)

    plt.xlabel("Quota per Arm", fontsize=14)
    plt.ylabel("Ratio to Oracle", fontsize=14)
    plt.title("Cumulative Reward Relative to Oracle", fontsize=14)
    plt.legend(fontsize=10)
    plt.ylim(0, 1)
    plt.xlim(1 - 0.2, 10 + 0.2)
    plt.grid(True)

    plt.subplot(1, 2, 2)
    for count0 in range(4):
        xvalue = torch.arange(quotarange) + 1
        mvalue = metric_active.mean(dim=1)[:, count0]
        stdvalue = metric_active.std(dim=1)[:, count0]
        lvalue, uvalue = bootstrap_mean_curve_CI(metric_active[:, :, count0].t())
        plt.plot(xvalue, mvalue, color=coloruse[count0], linestyle=linestyleuse[count0],
                 label=methodnameall[count0], linewidth=3)
        plt.scatter(xvalue, mvalue, color=coloruse[count0])
        if stdco > 1e-5:
            plt.fill_between(xvalue, lvalue, uvalue, color=coloruse[count0], alpha=0.3)

    plt.xlabel("Quota per Arm", fontsize=14)
    plt.ylabel("Ratio to Oracle", fontsize=14)
    plt.title("Terminal Active Agents Relative to Oracle", fontsize=14)
    plt.legend(fontsize=10)
    plt.ylim(-0.02, 1.02)
    plt.xlim(1 - 0.2, 10 + 0.2)
    plt.grid(True)
    plt.gcf().canvas.manager.set_window_title("Quota sensitivity")
    plt.show()
else:
    print("No Data")