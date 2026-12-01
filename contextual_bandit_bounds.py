"""
OFUL
"""

import torch

def contextual_bandit(get_predict_bound_contextual,trust, trust_threshold, true_dif_reward_back, N, d, M, xx_bar, xy_bar, band_part1,
        coming_agent, agent_x, oc_baseline_coming_agent,error_rate=0.05,
        IC_matrix=None, pull_or_not=None, oc_baseline=None,Use_Individual_Rationality=True,
        use_sparse=True, parallel_num=4, largevalue=1e5,
        truncate=False):
    if Use_Individual_Rationality:
        need_lower = torch.zeros(len(coming_agent), dtype=bool)
        low_trust_low = torch.where(trust <= trust_threshold)[0]
        need_lower[low_trust_low] = True
    else:
        need_lower = None

    usex = get_predict_bound_contextual(N=N, d=d, M=M, xx_bar=xx_bar,xy_bar=xy_bar,band_part1=band_part1,
                             coming_agent=coming_agent, agent_x=agent_x,
                             error_rate = error_rate,need_lower=need_lower,
                             IC_matrix=IC_matrix, pull_or_not=pull_or_not, oc_baseline=oc_baseline,
                             use_sparse=use_sparse, parallel_num=parallel_num, largevalue=largevalue)
    usex -= oc_baseline_coming_agent.unsqueeze(1)
    return usex


def _model_matrix(N, d, M, X_all, agent_number, recommend_arm):
    X_all = torch.as_tensor(X_all, dtype=torch.float64)
    device = X_all.device
    agent_number = torch.as_tensor(agent_number, dtype=torch.long, device=device)
    recommend_arm = torch.as_tensor(recommend_arm, dtype=torch.long, device=device)
    rows = torch.arange(len(X_all), device=device)

    model_matrix = torch.zeros(len(X_all), N*d + N*M,
                               dtype=X_all.dtype, device=device)
    beta_columns = recommend_arm[:, None]*d + torch.arange(d, device=device)
    model_matrix[rows[:, None], beta_columns] = X_all.clone()
    g_columns = N*d + agent_number*N + recommend_arm
    model_matrix[rows, g_columns] = 1.0
    return model_matrix


def update_matrix_oful(N, d, M, X_all, agent_number, recommend_arm, pull_times,
                         reward, pull_or_not, sigma, error_rate=0.05,
                         Use_Incentive_Compatibility=True, get_c=None, target=None):
    model_matrix = _model_matrix(N, d, M, X_all, agent_number, recommend_arm)
    pull_or_not = torch.as_tensor(pull_or_not, dtype=torch.bool,
                                 device=model_matrix.device)
    Fx = model_matrix[pull_or_not]
    Fy = torch.as_tensor(reward, dtype=Fx.dtype, device=Fx.device)
    if Fy.ndim != 1 or len(Fy) != len(Fx):
        raise ValueError("reward must contain exactly the accepted rewards.")

    xx_increment = Fx.T @ Fx
    xy_increment = Fx.T @ Fy
    band_increment = torch.zeros(N*d + N*M, dtype=Fx.dtype, device=Fx.device)
    if Use_Incentive_Compatibility:
        X_all = torch.as_tensor(X_all, dtype=Fx.dtype, device=Fx.device)
        IC_matrix = torch.cat((model_matrix, -X_all,
                               -torch.ones(len(X_all), 1,
                                           dtype=Fx.dtype, device=Fx.device)), dim=1).float()
    else:
        IC_matrix = 0
    return xx_increment.float(), xy_increment.float(), band_increment.float(), IC_matrix


def _prediction_terms(N, d, M, xx_bar, xy_bar, coming_agent, agent_x,
                      regularization_strength):
    if regularization_strength <= 0:
        raise ValueError("regularization_strength must be positive.")
    xx_bar = torch.as_tensor(xx_bar, dtype=torch.float64)
    device = xx_bar.device
    xy_bar = torch.as_tensor(xy_bar, dtype=xx_bar.dtype, device=device)
    coming_agent = torch.as_tensor(coming_agent, dtype=torch.long, device=device)
    agent_x = torch.as_tensor(agent_x, dtype=xx_bar.dtype, device=device)
    K = len(coming_agent)

    agents = coming_agent.repeat(N)
    arms = torch.arange(N, device=device).repeat_interleave(K)
    features = _model_matrix(N, d, M, agent_x.repeat(N, 1), agents, arms)

    P = N*d + N*M
    V = xx_bar + regularization_strength*torch.eye(P, dtype=xx_bar.dtype, device=device)
    theta_hat = torch.linalg.solve(V, xy_bar)
    V_inverse_features = torch.linalg.solve(V, features.T)
    mean = features @ theta_hat
    variance_factor = (features * V_inverse_features.T).sum(dim=1)
    width = variance_factor.clamp_min(0).sqrt()
    return mean.reshape(N, K).T, width.reshape(N, K).T, V

def get_predict_bound_oful(N, d, M, xx_bar, xy_bar, band_part1,
                           coming_agent, agent_x,
                           error_rate=0.05, need_lower=None,
                           IC_matrix=None, pull_or_not=None, oc_baseline=None,
                           relax=True, use_sparse=True, parallel_num=4,
                           largevalue=1e5,
                           noise_scale_bound=None, parameter_norm_bound=None,
                           regularization_strength=1.0):
    # Extra inputs:
    # noise_scale_bound = sub-Gaussian parameter sigma: scalar or length-N vector.
    # parameter_norm_bound = known scalar upper bound on ||eta*||_2
    if noise_scale_bound is None or parameter_norm_bound is None:
        raise ValueError("OFUL requires noise_scale_bound and parameter_norm_bound.")
    if not 0 < error_rate < 1:
        raise ValueError("error_rate must be between 0 and 1.")
    mean, width, V = _prediction_terms(
        N, d, M, xx_bar, xy_bar, coming_agent, agent_x, regularization_strength)
    noise_scale = torch.as_tensor(noise_scale_bound, dtype=V.dtype, device=V.device).max()
    parameter_norm_bound = torch.as_tensor(parameter_norm_bound, dtype=V.dtype, device=V.device)
    if noise_scale < 0 or parameter_norm_bound.ndim != 0 or parameter_norm_bound < 0:
        raise ValueError("noise_scale_bound and the scalar parameter_norm_bound must be nonnegative.")

    P = N*d + N*M
    log_det_V = torch.linalg.slogdet(V)[1]
    regularization_tensor = V.new_tensor(regularization_strength)
    delta = V.new_tensor(error_rate)
    log_det_ratio = (log_det_V - P*torch.log(regularization_tensor)).clamp_min(0)
    radius = noise_scale*torch.sqrt(log_det_ratio + 2*torch.log(1/delta))
    radius = radius + torch.sqrt(regularization_tensor)*parameter_norm_bound

    if need_lower is None:
        return (mean + radius*width).float()
    need_lower = torch.as_tensor(need_lower, dtype=torch.bool, device=V.device)
    return torch.where(need_lower[:, None], mean - radius*width, mean + radius*width).float()
