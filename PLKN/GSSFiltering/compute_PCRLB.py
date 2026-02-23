import torch


def compute_PCRLB(F, Q, R, track_truth, observer_truth, K, x_dim, P0):

    inv_R = torch.inverse(R)
    inv_Q = torch.inverse(Q)


    mc_num = track_truth.shape[0]
    pcrlb_total = torch.zeros(K, 1, mc_num)
    pcrlb_pos = torch.zeros(K, 1, mc_num)
    pcrlb_vel = torch.zeros(K, 1, mc_num)


    D11 = torch.matmul(F.T, torch.matmul(inv_Q, F))
    D12 = -torch.matmul(F.T, inv_Q)
    D21 = D12.T


    J_pcrlb = torch.zeros(x_dim, x_dim, K, mc_num)
    current_P_all = torch.zeros(x_dim, x_dim, K, mc_num)
    J_pcrlb[:, :, 0, :] = torch.inverse(P0).unsqueeze(2)


    X_true_all = track_truth  # [mc_num, x_dim, K]
    r0_all = observer_truth[:, :3, :]  # [mc_num, 3, K]

    for mc in range(mc_num):

        current_P_0 = P0.clone()
        current_P_0 = (current_P_0 + current_P_0.T) / 2.0
        current_P_all[:, :, 0, mc] = current_P_0

        for k in range(1, K):

            X_true = X_true_all[mc, :, k]
            r0 = r0_all[mc, :, k]

            dx = X_true[0] - r0[0]
            dy = X_true[1] - r0[1]
            dz = X_true[2] - r0[2]

            rho_sq = dx ** 2 + dy ** 2
            rho_xy = torch.sqrt(rho_sq)
            dist_sq = rho_sq + dz ** 2

            rho_xy_safe = torch.max(rho_xy, torch.tensor(1e-10))
            dist_sq_safe = torch.max(dist_sq, torch.tensor(1e-10))
            rho_sq_safe = torch.max(rho_sq, torch.tensor(1e-10))

            H = torch.zeros(2, x_dim)
            H[0, 0] = -dy / rho_sq_safe
            H[0, 1] = dx / rho_sq_safe
            H[0, 2:6] = 0

            H[1, 0] = -dx * dz / (rho_xy_safe * dist_sq_safe)
            H[1, 1] = -dy * dz / (rho_xy_safe * dist_sq_safe)
            H[1, 2] = rho_xy / dist_sq_safe
            H[1, 3:6] = 0


            J_meas = torch.matmul(H.T, torch.matmul(inv_R, H))

            D22 = inv_Q + J_meas
            temp_inv = torch.linalg.solve(J_pcrlb[:, :, k - 1, mc] + D11, D12)
            J_pcrlb[:, :, k, mc] = D22 - torch.matmul(D21, temp_inv)

            current_P = torch.linalg.inv(J_pcrlb[:, :, k, mc])
            current_P = (current_P + current_P.T) / 2.0  # 对称化
            current_P_all[:, :, k, mc] = current_P


        pos_cov = current_P_all[0:3, 0:3, :, mc]  # (3,3,K)
        pos_cov = pos_cov.permute(2, 0, 1)  # (K,3,3)
        pos_diag = torch.diagonal(pos_cov, dim1=1, dim2=2)  # (K,3)
        pcrlb_pos[:, 0, mc] = torch.mean(torch.sqrt(pos_diag), dim=1)  # (K,)


        vel_cov = current_P_all[3:6, 3:6, :, mc]  # (3,3,K)
        vel_cov = vel_cov.permute(2, 0, 1)  # (K,3,3)
        vel_diag = torch.diagonal(vel_cov, dim1=1, dim2=2)  # (K,3)
        pcrlb_vel[:, 0, mc] = torch.mean(torch.sqrt(vel_diag), dim=1)  # (K,)

        total_cov = current_P_all[0:6, 0:6, :, mc]  # (3,3,K)
        total_cov = total_cov.permute(2, 0, 1)  # (K,3,3)
        total_diag = torch.diagonal(total_cov, dim1=1, dim2=2)  # (K,3)
        pcrlb_total[:, 0, mc] = torch.mean(torch.sqrt(total_diag), dim=1)  # (K,)



    pcrlb_pos_avg = torch.mean(pcrlb_pos, dim=2)  # [K,1]
    pcrlb_vel_avg = torch.mean(pcrlb_vel, dim=2)  # [K,1]
    pcrlb_total_avg = torch.mean(pcrlb_total, dim=2)  # [K,1]

    return pcrlb_total_avg, pcrlb_pos_avg, pcrlb_vel_avg