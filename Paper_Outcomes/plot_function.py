import pickle
import torch
import matplotlib.pyplot as plt
from scipy.stats import ttest_rel
import numpy as np


def bootstrap_mean_curve_CI(Y, B=1000, alpha=0.05):
    N, T = Y.shape
    mean_curve = Y.mean(dim=0)
    std_curve = Y.std(dim=0, unbiased=True) / (torch.sqrt(torch.tensor(N, dtype=Y.dtype)) + 1e-5)

    indices = torch.randint(0, N, (B, N))
    Yb = Y[indices]

    mean_b = Yb.mean(dim=1)
    std_b = Yb.std(dim=1, unbiased=True) / (torch.sqrt(torch.tensor(N, dtype=Y.dtype)) + 1e-5)
    z_b = (mean_b - mean_curve) / (std_b + 1e-5)

    max_abs_z = z_b.abs().max(dim=1).values
    c_alpha = torch.quantile(max_abs_z, 1 - alpha)
    lower = mean_curve - c_alpha * std_curve
    upper = mean_curve + c_alpha * std_curve

    return lower, upper


def get_plot(outall, methodnameall,paroracleloc=-1, oracleloc=-2, coloruse=None, linestyleuse=None, need_std=True,
             criuse=[1, 2], method_plot=None, need_regret=True,outall2 = None,methodnameall2=None):
    if np.isscalar(need_regret):
        need_regret = [need_regret]
    if len(need_regret) == 1:
        need_regret = need_regret * len(criuse)

    T = len(outall[0][0][0]) - 1
    ll = torch.zeros(len(outall), len(outall[0]), T + 1, 4)
    for loopind in range(len(outall)):
        for methodind in range(len(outall[0])):
            for criind in range(4):
                ll[loopind, methodind, :, criind] = outall[loopind][methodind][criind].float().clone()
    if outall2 is not None:
        ll2 = torch.zeros(len(outall2),len(outall2[0]),T+1,4)
        for loopind in range(len(outall2)):
            for methodind in range(len(outall2[0])):
                for criind in range(4):
                    ll2[loopind,methodind,:,criind ] = outall2[loopind][methodind][criind].float().clone()
    crinames = ["Average Trust", "Pull",
                "Reward", "Active Agents"]

    if coloruse is None:
        if (len(outall[0]) == 6 and (any(need_regret))) or (len(outall[0]) < 6):
            coloruse = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd','#17becf', '#8c564b', '#333333']
        else:
            coloruse = ['#1b9e77', '#d95f02', '#7570b3', '#e7298a', '#66a61e',
                        '#e6ab02', '#a6761d', '#666666', '#1f78b4']

    if linestyleuse is None:
        linestyleuse = ['-', '--', '-.', ':', (0, (5, 1)),
                        (0, (3, 5, 1, 5)), (0, (1, 1)), (0, (2, 2)), (0, (3, 1, 1, 1))]

    if method_plot is None:
        method_plot = range(len(outall[0]))
    plotcount = 1
    for criind in criuse:
        plt.subplot(1, len(criuse), plotcount)
        count0 = 0
        for methodind in method_plot:
            flag1 = (methodind != oracleloc) and ((methodind - len(outall[0])) != oracleloc) and (
                    methodind != paroracleloc) and ((methodind - len(outall[0])) != paroracleloc)
            flag = ((flag1) or (not any(need_regret)))
            if flag:
                start = 0 if criind in [0, 3] else 1
                if need_regret[plotcount - 1]:
                    pltvalue = ll[:, oracleloc, start:, criind] - ll[:, methodind, start:, criind]
                else:
                    pltvalue = ll[:, methodind, start:, criind]
                if criind in [1, 2]:
                    pltvalue = torch.cumsum(pltvalue, dim=1)

                mvalue = pltvalue.mean(dim=0)
                if need_std:
                    lvalue, uvalue = bootstrap_mean_curve_CI(pltvalue.clone(), B=1000, alpha=0.05)

                xvalue = torch.arange(pltvalue.shape[1]) + start
                plt.plot(xvalue, mvalue,
                         color=coloruse[count0], linestyle=linestyleuse[count0],
                         label=methodnameall[methodind], linewidth=3)
                if need_std:
                    plt.fill_between(xvalue, lvalue, uvalue, color=coloruse[count0], alpha=0.3)
                count0 += 1

                plt.xlabel("Time", fontsize=14)
        if outall2 is not None:
            for methodind in range(len(outall2[0])):
                flag1 = (methodind != oracleloc) and ((methodind - len(outall2[0])) != oracleloc) and (
                        methodind != paroracleloc) and ((methodind - len(outall2[0])) != paroracleloc)
                flag = ((flag1) or (not any(need_regret)))
                if flag:
                    start = 0 if criind in [0, 3] else 1
                    if need_regret[plotcount - 1]:
                        pltvalue = ll2[:, oracleloc, start:, criind] - ll2[:, methodind, start:, criind]
                    else:
                        pltvalue = ll2[:, methodind, start:, criind]
                    if criind in [1, 2]:
                        pltvalue = torch.cumsum(pltvalue, dim=1)

                    mvalue = pltvalue.mean(dim=0)
                    if need_std:
                        lvalue, uvalue = bootstrap_mean_curve_CI(pltvalue.clone(), B=1000, alpha=0.05)

                    xvalue = torch.arange(pltvalue.shape[1]) + start
                    plt.plot(xvalue, mvalue,
                             color=coloruse[count0], linestyle=linestyleuse[count0],
                             label=methodnameall2[methodind], linewidth=3)
                    if need_std:
                        plt.fill_between(xvalue, lvalue, uvalue, color=coloruse[count0], alpha=0.3)
                    count0 += 1
        if need_regret[plotcount - 1]:
            temp = " Regret"
        else:
            temp = ""
        plt.ylabel(crinames[criind] + temp, fontsize=14)
        titlename = "Cumulative " + crinames[criind] + temp if criind in [1, 2] else crinames[criind] + temp
        plt.title(titlename, fontsize=14)
        if plotcount == 1:
            plt.legend(fontsize=10, loc='upper left')
        plt.ylim(0, None)
        plt.grid(True)
        plotcount += 1


def plot_quantile(outall, methodnameall, testloc=None, oracleloc=-2, smooth=2, meanprint=False,
                  coloruse=None, linestyleuse=None, qquse=[0, 0.8, 0.9, 0.95], methodloc=None, useregret=True,
                  ylimu=[None], yliml=[None]):
    if len(ylimu) == 1:
        ylimu = ylimu * len(qquse)
    if len(yliml) == 1:
        yliml = yliml * len(qquse)
    T = len(outall[0][0][0]) - 1
    ll = torch.zeros(len(outall), len(outall[0]), T + 1, 4)
    for loopind in range(len(outall)):
        for methodind in range(len(outall[0])):
            for criind in range(4):
                ll[loopind, methodind, :, criind] = outall[loopind][methodind][criind].float().clone()
    if meanprint:
        for methodind in range(len(outall[0])):
            print(methodnameall[methodind], " mean: ", ll[:, methodind, :, :].mean(dim=(0, 1)), flush=True)
            print(methodnameall[methodind], " std: ", ll[:, methodind, :].std(dim=(0, 1)), flush=True)
    crinames = ["Average Trust", "Number of Pulls",
                "Reward", "Active Agents"]

    for criind in range(4):
        if testloc is not None:
            tt, pv = ttest_rel(ll[:, testloc[0], :, criind].mean(dim=1), ll[:, testloc[1], criind].mean(dim=1))
            print(crinames[criind], "test: ", pv)

    methodrange = methodloc
    if methodloc is None:
        methodrange = range(len(outall[0]) - 2)

    if coloruse is None:
        if len(methodrange) <= 6:
            coloruse = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
        else:
            coloruse = ['#1b9e77', '#d95f02', '#7570b3', '#e7298a', '#66a61e',
                        '#e6ab02', '#a6761d', '#666666', '#1f78b4']

    if linestyleuse is None:
        linestyleuse = ['-', '--', '-.', ':', (0, (5, 1)),
                        (0, (3, 5, 1, 5)), (0, (1, 1)), (0, (2, 2)), (0, (3, 1, 1, 1))]

    countqq = 0
    criind = 2

    for qq in qquse:
        countqq += 1
        plt.subplot(1, len(qquse), countqq)
        count0 = 0
        for methodind in methodrange:
            if (methodind != oracleloc) and ((methodind - len(outall[0])) != oracleloc):

                start = 0 if criind in [0, 3] else 1
                if useregret:
                    pltvalue = ll[:, oracleloc, start:, criind] - ll[:, methodind, start:, criind]
                else:
                    pltvalue = ll[:, methodind, start:, criind]

                if criind in [1, 2]:
                    pltvalue = torch.cumsum(pltvalue, dim=1)
                if qq == 0:
                    mvalue = pltvalue.mean(dim=0)
                else:
                    mvalue = pltvalue.quantile(qq, dim=0)
                xvalue = torch.arange(pltvalue.shape[1]) + start
                plt.plot(xvalue, mvalue,
                         color=coloruse[count0], linestyle=linestyleuse[count0],
                         label=methodnameall[methodind], linewidth=3)

                count0 += 1

                plt.xlabel("Time", fontsize=14)
                if useregret:
                    plt.ylabel("Cumulative Reward Regret", fontsize=14)
                else:
                    plt.ylabel("Total Revenue", fontsize=14)
        titlename = "Mean" if qq == 0 else str(int(qq * 100)) + "% Quantile"
        plt.title(titlename, fontsize=14)
        if countqq == 1:
            plt.legend(fontsize=10, loc='upper left')
        plt.ylim(yliml[countqq - 1], ylimu[countqq - 1])
        plt.grid(True)

import seaborn as sns
import matplotlib.colors as mcolors
def plot_coldstart(outall, methodnameall, testloc=None, oracleloc=-2, smooth=2, meanprint=False,
              coloruse=None, linestyleuse=None):
    T = len(outall[0][0][0]) - 1
    ll = torch.zeros(len(outall), len(outall[0]), T + 1, 4)
    for loopind in range(len(outall)):
        for methodind in range(len(outall[0])):
            for criind in range(4):
                ll[loopind, methodind, :, criind] = outall[loopind][methodind][criind].float().clone()

    crinames = ["Average Trust", "Number of Pulls",
                "Total Revenue", "Active Agents"]

    if coloruse is None:
        if len(outall[0]) == 6:
            coloruse = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
        else:
            coloruse = ['#1b9e77', '#d95f02', '#7570b3', '#e7298a', '#66a61e',
                        '#e6ab02', '#a6761d', '#666666', '#1f78b4']
    coloruse = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
    fade = 0.5

    def fade_color(hex_color, fade):
        rgb = np.array(mcolors.to_rgb(hex_color))
        rgb_fade = 1 - (1 - rgb) * fade
        return mcolors.to_hex(rgb_fade)

    fade_colors = [fade_color(c, fade) for c in coloruse]

    if linestyleuse is None:
        linestyleuse = ['-', '--', '-.', ':', (0, (5, 1)),
                        (0, (3, 5, 1, 5)), (0, (1, 1)), (0, (2, 2)), (0, (3, 1, 1, 1))]

    criind = 2
    pltvalue = 3 - ll[:, :3, :, criind]
    pltvalue = pltvalue.sum(dim=2) / T
    data = [pltvalue[:, 0].numpy(), pltvalue[:, 1].numpy(), pltvalue[:, 2].numpy()]

    ax = sns.violinplot(data=data, inner=None, bw_method=0.05,
                        palette=fade_colors[:3], linewidth=0.75)
    plt.xticks(ticks=[0, 1, 2], labels=methodnameall[:3])
    plt.ylabel(r"$R/T$")

    def get_plot_nonlinear(outall, methodnameall, testloc=None, oracleloc=-2, paroracleloc=-1, smooth=2,
                           meanprint=False,
                           coloruse=None, linestyleuse=None):
        T = len(outall[0][0][0]) - 1
        ll = torch.zeros(len(outall), len(outall[0]), T + 1, 4)
        for loopind in range(len(outall)):
            for methodind in range(len(outall[0])):
                for criind in range(4):
                    ll[loopind, methodind, :, criind] = outall[loopind][methodind][criind].float().clone()

        crinames = ["Average Trust", "Pull Regret",
                    "Reward Regret", "Active Agents"]
        if coloruse is None:
            if len(outall[0]) == 6:
                coloruse = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
            else:
                coloruse = ['#1b9e77', '#d95f02', '#7570b3', '#e7298a', '#66a61e',
                            '#e6ab02', '#a6761d', '#666666', '#1f78b4']

        if linestyleuse is None:
            linestyleuse = ['-', '--', '-.', ':', (0, (5, 1)),
                            (0, (3, 5, 1, 5)), (0, (1, 1)), (0, (2, 2)), (0, (3, 1, 1, 1))]

        countplt = 0
        for criind in [2]:
            countplt += 1
            count0 = 0
            for methodind in range(len(outall[0])):
                if (methodind != oracleloc) and ((methodind - len(outall[0])) != oracleloc) and (
                        methodind != paroracleloc) and ((methodind - len(outall[0])) != paroracleloc):

                    start = 0 if criind in [0, 3] else 1
                    pltvalue = ll[:, oracleloc, start:, criind] - ll[:, methodind, start:, criind]
                    if criind in [1, 2]:
                        pltvalue = torch.cumsum(pltvalue, dim=1)
                    mvalue = pltvalue.mean(dim=0)
                    lvalue, uvalue = bootstrap_mean_curve_CI(pltvalue.clone(), B=1000, alpha=0.05)
                    lvalue, uvalue = 0, 0

                    xvalue = torch.arange(pltvalue.shape[1]) + start
                    plt.plot(xvalue, mvalue,
                             color=coloruse[count0], linestyle=linestyleuse[count0],
                             label=methodnameall[methodind], linewidth=3)
                    plt.fill_between(xvalue, lvalue, uvalue, color=coloruse[count0], alpha=0.3)
                    count0 += 1

                    plt.xlabel("Time", fontsize=14)
            plt.ylabel(crinames[criind], fontsize=14)
            plt.legend(fontsize=10, loc='upper left')
            plt.ylim(0, None)
            plt.grid(True)

    def trjectory(outall, methodnameall, oracleloc=-2, smooth=2, titlename="", criuse=[3, 2],
                  coloruse=None, linestyleuse=None, reward_use_regret=False, needylab=False):
        T = len(outall[0][0][0]) - 1
        ll = torch.zeros(len(outall), len(outall[0]), T + 1, 4)
        for loopind in range(len(outall)):
            for methodind in range(len(outall[0])):
                for criind in range(4):
                    ll[loopind, methodind, :, criind] = outall[loopind][methodind][criind].float().clone()
        crinames = ["Normalized Average Trust", "Cumulative Pull",
                    "Cumulative Reward", "Active Agents"]
        if reward_use_regret:
            crinames[1] += " Regret"
            crinames[2] += " Regret"

        if coloruse is None:
            if len(outall[0]) == 6:
                coloruse = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
            else:
                coloruse = ['#1b9e77', '#d95f02', '#7570b3', '#e7298a', '#66a61e',
                            '#e6ab02', '#a6761d', '#666666', '#1f78b4']

        if linestyleuse is None:
            linestyleuse = ['-', '--', '-.', ':', (0, (5, 1)),
                            (0, (3, 5, 1, 5)), (0, (1, 1)), (0, (2, 2)), (0, (3, 1, 1, 1))]

        count0 = 0
        start = 1
        criind1 = criuse[0]
        criind2 = criuse[1]
        for methodind in range(len(outall[0]) - 2):
            if (methodind != oracleloc) and ((methodind - len(outall[0])) != oracleloc):

                if criind1 in [1, 2]:
                    if reward_use_regret:
                        pltvalue = ll[:, oracleloc, start:, criind1] - ll[:, methodind, start:, criind1]
                    else:
                        pltvalue = ll[:, methodind, start:, criind1]
                    pltvalue = torch.cumsum(pltvalue, dim=1)
                else:
                    pltvalue = ll[:, methodind, start:, criind1]
                mvalue1 = pltvalue.mean(dim=0)

                if criind2 in [1, 2]:
                    if reward_use_regret:
                        pltvalue = ll[:, oracleloc, start:, criind2] - ll[:, methodind, start:, criind2]
                    else:
                        pltvalue = ll[:, methodind, start:, criind2]
                    pltvalue = torch.cumsum(pltvalue, dim=1)
                else:
                    pltvalue = ll[:, methodind, start:, criind2]
                mvalue2 = pltvalue.mean(dim=0)
                plt.plot(mvalue1, mvalue2,
                         color=coloruse[count0], linestyle=linestyleuse[count0],
                         label=methodnameall[methodind], linewidth=3)

                tcampare = [int(T * 0.25), int(T * 0.5), int(T * 0.75)]

                plt.scatter(mvalue1[tcampare], mvalue2[tcampare],
                            color=coloruse[count0], s=40, zorder=5)

                count0 += 1

        plt.scatter(mvalue1[0], mvalue2[0], s=40, zorder=5, color="black", clip_on=False)
        plt.xlabel(crinames[criind1], fontsize=14)
        if needylab:
            plt.ylabel(crinames[criind2], fontsize=14)
        plt.ylim(0, None)
        plt.title(titlename, fontsize=14)
        plt.legend(fontsize=10, loc='upper left')
        plt.grid(True)


def get_plot_nonlinear(outall, methodnameall, testloc=None, oracleloc=-2, paroracleloc=-1, smooth=2, meanprint=False,
             coloruse=None, linestyleuse=None):
    T = len(outall[0][0][0]) - 1
    ll = torch.zeros(len(outall), len(outall[0]), T + 1, 4)
    for loopind in range(len(outall)):
        for methodind in range(len(outall[0])):
            for criind in range(4):
                ll[loopind, methodind, :, criind] = outall[loopind][methodind][criind].float().clone()

    crinames = ["Average Trust", "Pull Regret",
                "Reward Regret", "Active Agents"]
    if coloruse is None:
        if len(outall[0]) == 6:
            coloruse = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
        else:
            coloruse = ['#1b9e77', '#d95f02', '#7570b3', '#e7298a', '#66a61e',
                        '#e6ab02', '#a6761d', '#666666', '#1f78b4']

    if linestyleuse is None:
        linestyleuse = ['-', '--', '-.', ':', (0, (5, 1)),
                        (0, (3, 5, 1, 5)), (0, (1, 1)), (0, (2, 2)), (0, (3, 1, 1, 1))]

    countplt = 0
    for criind in [2]:
        countplt += 1
        count0 = 0
        for methodind in range(len(outall[0])):
            if (methodind != oracleloc) and ((methodind - len(outall[0])) != oracleloc) and (
                    methodind != paroracleloc) and ((methodind - len(outall[0])) != paroracleloc):

                start = 0 if criind in [0, 3] else 1
                pltvalue = ll[:, oracleloc, start:, criind] - ll[:, methodind, start:, criind]
                if criind in [1, 2]:
                    pltvalue = torch.cumsum(pltvalue, dim=1)
                mvalue = pltvalue.mean(dim=0)
                lvalue, uvalue = bootstrap_mean_curve_CI(pltvalue.clone(), B=1000, alpha=0.05)
                lvalue, uvalue = 0, 0

                xvalue = torch.arange(pltvalue.shape[1]) + start
                plt.plot(xvalue, mvalue,
                         color=coloruse[count0], linestyle=linestyleuse[count0],
                         label=methodnameall[methodind], linewidth=3)
                plt.fill_between(xvalue, lvalue, uvalue, color=coloruse[count0], alpha=0.3)
                count0 += 1

                plt.xlabel("Time", fontsize=14)
        plt.ylabel(crinames[criind], fontsize=14)
        plt.legend(fontsize=10, loc='upper left')
        plt.ylim(0, None)
        plt.grid(True)

def trjectory(outall, methodnameall, oracleloc=-2, smooth=2, titlename="", criuse=[3, 2],
             coloruse=None, linestyleuse=None, reward_use_regret=False, needylab=False):
    T = len(outall[0][0][0]) - 1
    ll = torch.zeros(len(outall), len(outall[0]), T + 1, 4)
    for loopind in range(len(outall)):
        for methodind in range(len(outall[0])):
            for criind in range(4):
                ll[loopind, methodind, :, criind] = outall[loopind][methodind][criind].float().clone()
    crinames = ["Normalized Average Trust", "Cumulative Pull",
                "Cumulative Reward", "Active Agents"]
    if reward_use_regret:
        crinames[1] += " Regret"
        crinames[2] += " Regret"

    if coloruse is None:
        if len(outall[0]) == 6:
            coloruse = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
        else:
            coloruse = ['#1b9e77', '#d95f02', '#7570b3', '#e7298a', '#66a61e',
                        '#e6ab02', '#a6761d', '#666666', '#1f78b4']

    if linestyleuse is None:
        linestyleuse = ['-', '--', '-.', ':', (0, (5, 1)),
                        (0, (3, 5, 1, 5)), (0, (1, 1)), (0, (2, 2)), (0, (3, 1, 1, 1))]

    count0 = 0
    start = 1
    criind1 = criuse[0]
    criind2 = criuse[1]
    for methodind in range(len(outall[0]) - 2):
        if (methodind != oracleloc) and ((methodind - len(outall[0])) != oracleloc):

            if criind1 in [1, 2]:
                if reward_use_regret:
                    pltvalue = ll[:, oracleloc, start:, criind1] - ll[:, methodind, start:, criind1]
                else:
                    pltvalue = ll[:, methodind, start:, criind1]
                pltvalue = torch.cumsum(pltvalue, dim=1)
            else:
                pltvalue = ll[:, methodind, start:, criind1]
            mvalue1 = pltvalue.mean(dim=0)

            if criind2 in [1, 2]:
                if reward_use_regret:
                    pltvalue = ll[:, oracleloc, start:, criind2] - ll[:, methodind, start:, criind2]
                else:
                    pltvalue = ll[:, methodind, start:, criind2]
                pltvalue = torch.cumsum(pltvalue, dim=1)
            else:
                pltvalue = ll[:, methodind, start:, criind2]
            mvalue2 = pltvalue.mean(dim=0)
            plt.plot(mvalue1, mvalue2,
                     color=coloruse[count0], linestyle=linestyleuse[count0],
                     label=methodnameall[methodind], linewidth=3)

            tcampare = [int(T * 0.25), int(T * 0.5), int(T * 0.75)]

            plt.scatter(mvalue1[tcampare], mvalue2[tcampare],
                        color=coloruse[count0], s=40, zorder=5)

            count0 += 1

    plt.scatter(mvalue1[0], mvalue2[0], s=40, zorder=5, color="black", clip_on=False)
    plt.xlabel(crinames[criind1], fontsize=14)
    if needylab:
        plt.ylabel(crinames[criind2], fontsize=14)
    plt.ylim(0, None)
    plt.title(titlename, fontsize=14)
    plt.legend(fontsize=10, loc='upper left')
    plt.grid(True)







