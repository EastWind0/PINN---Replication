# -*- coding: utf-8 -*-
"""
Created on Wed Feb  5 20:01:15 2020

@author: sifan
"""

import tensorflow.compat.v1 as tf
tf.disable_v2_behavior()
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import griddata
from Stefan1D_2p_models_tf import Sampler, DataSampler, Stefan1D_2P_inverse_III
import os

if __name__ == '__main__':
    seed = int(os.environ.get('DEEPSTEFAN_SEED', '1234'))
    np.random.seed(seed)
    tf.set_random_seed(seed)
    results_dir = os.path.abspath(os.environ.get('DEEPSTEFAN_RESULTS', 'results'))
    figures_dir = os.path.join(results_dir, 'figures')
    checkpoints_dir = os.path.abspath(os.environ.get('DEEPSTEFAN_CHECKPOINTS', os.path.join(results_dir, 'checkpoints')))
    os.makedirs(figures_dir, exist_ok=True)
    os.makedirs(checkpoints_dir, exist_ok=True)
    
    # Exact u1
    def u1(x):
        # x = (x, t)
        t = x[:,1:2]   # compute t first! otherwise x is changed!
        x = x[:,0:1]
        
        u1 = 2 * (np.exp((t + 0.5 - x) / 2) - 1)
        return u1

    # Exact u2
    def u2(x):
        # x = (x, t)
        t = x[:, 1:2] 
        x = x[:, 0:1]

        u2 = np.exp(t + 0.5 - x) - 1
        return u2

    # Exact s
    def s(x):
        t = x[:, 1:2]
        s = t + 0.5
        return s

    # Exact u
    def u(x):
        return np.where(x[:, 0:1] <= s(x), u1(x), u2(x))

    def I(x):
        z = 1.0
        N = x.shape[0]
        return z * np.ones((N, 1))

    # Initial condition for s
    def s_0(x):
        z = 0.5
        N = x.shape[0]
        return z * np.ones((N, 1))


    # Domain boundaries
    bc_coords = np.array([[0.0, 0.0],
                          [0.0, 0.0]])
    dom_coords = np.array([[0.0, 0.0],
                           [2.0, 1.0]])

    # Create boundary conditions samplers
    bcs_sampler = Sampler(2, bc_coords, lambda x: s_0(x), name='Boundary Condition')
    Sbc_sampler = Sampler(2, dom_coords, lambda x: I(x), name='Stefan Boundary Condition')
    SNc_sampler = Sampler(2, dom_coords, lambda x: I(x), name='Neumann Boundary Condition')

    # Create residual sampler
    res_sampler = Sampler(2, dom_coords, lambda x: u(x), name='Forcing')

    data_X, data_u = res_sampler.sample(200)

    data_sampler = DataSampler(data_X, data_u)

    # Define model
    layers_u = [2, 100, 100, 100, 2]
    layers_s = [1, 100, 100, 100, 1]  # or we can map s to (t, s(t))
    
    # Method
    # M1 : Standard PINNs
    # M2 : PINNs with adaptive learning rate method
    method = os.environ.get('DEEPSTEFAN_METHOD', 'M1')
    if method not in ('M1', 'M2', 'M3', 'M3.2', 'M3.3', 'M3.4', 'M4', 'M5', 'M6'):
        raise ValueError("DEEPSTEFAN_METHOD must be M1, M2, M3, M3.2, M3.3, M3.4, M4, M5 or M6")
    alpha_constraint = os.environ.get('DEEPSTEFAN_ALPHA_CONSTRAINT', 'raw')
    if alpha_constraint not in ('raw', 'softplus'):
        raise ValueError("DEEPSTEFAN_ALPHA_CONSTRAINT must be raw or softplus")
    switch_iter = int(os.environ.get('DEEPSTEFAN_SWITCH_ITER', '4000'))
    model = Stefan1D_2P_inverse_III(
        layers_u, layers_s, bcs_sampler, Sbc_sampler, SNc_sampler,
        res_sampler, data_sampler, method, alpha_constraint=alpha_constraint,
        switch_iter=switch_iter)

    # Train the model
    n_iter = int(os.environ.get('DEEPSTEFAN_NITER', '40000'))
    model.train(nIter=n_iter, batch_size=128)
    if os.environ.get('DEEPSTEFAN_SAVE_CHECKPOINT', '1') == '1':
        model.saver.save(model.sess, os.path.join(checkpoints_dir, 'model'))

    # Test data
    nn = 100
    x = np.linspace(dom_coords[0, 0], dom_coords[1, 0], nn)[:, None]
    t = np.linspace(dom_coords[0, 1], dom_coords[1, 1], nn)[:, None]
    X, T = np.meshgrid(x, t)
    X_star = np.hstack((X.flatten()[:, None], T.flatten()[:, None]))

    u_star = u(X_star)
    s_star = s(X_star)

    plt.plot(data_X[:, 0:1], data_X[:, 1:2], 'o')
    plt.plot(s_star, X_star[:, 1:2], )
    plt.savefig(os.path.join(figures_dir, 'training_points.png'), dpi=200, bbox_inches='tight')
    plt.show()

    # Predictions
    u_pred = model.predict_u(X_star)
    s_pred = model.predict_s(X_star)

    error_u = np.linalg.norm(u_star - u_pred, 2) / np.linalg.norm(u_star, 2)
    error_s = np.linalg.norm(s_star - s_pred, 2) / np.linalg.norm(s_star, 2)

    print('Relative L2 error_u: {:.2e}'.format(error_u))
    print('Relative L2 error_s: {:.2e}'.format(error_s))
    np.savez(os.path.join(results_dir, 'predictions.npz'), X=X_star, u_exact=u_star, u_pred=u_pred, s_exact=s_star, s_pred=s_pred, data_X=data_X, data_u=data_u, alpha_1=np.asarray(model.alpha_1_log), alpha_2=np.asarray(model.alpha_2_log))

     # Plot
    U_star = griddata(X_star, u_star.flatten(), (X, T), method='cubic')
    U_pred = griddata(X_star, u_pred.flatten(), (X, T), method='cubic')
    
    t = np.linspace(0,1, 100)[:, None]
    x = np.zeros_like(t)
    x_star = np.concatenate((x,t), axis=1)
    
    s_star = s(x_star)
    s_pred = model.predict_s(x_star)
    error_s = np.abs(s_star - s_pred)

    fig_1 = plt.figure(1, figsize=(18, 5))
    plt.subplot(1, 3, 1)
    plt.plot(data_X[:,0:1], data_X[:,1:2], 'x', color='black')
    plt.plot(s_star, t, color='black', linewidth=2)
    plt.pcolor(X, T, U_star, cmap='jet')
    plt.colorbar()
    plt.xlabel(r'$x$')
    plt.ylabel(r'$t$')
    plt.title('Exact $u(x, t)$')
    
    plt.subplot(1, 3, 2)
    plt.pcolor(X, T, U_pred, cmap='jet')
    plt.plot(s_pred, t, color='black', linewidth=2)
    plt.colorbar()
    plt.xlabel(r'$x$')
    plt.ylabel(r'$t$')
    plt.title('Predicted $u(x, t)$')

    plt.subplot(1, 3, 3)
    plt.pcolor(X, T, np.abs(U_star - U_pred), cmap='jet')
    plt.colorbar(format='%.0e')
    plt.xlabel(r'$x$')
    plt.ylabel(r'$t$')
    plt.title('Absolute error')
    
    plt.tight_layout()
    plt.savefig(os.path.join(figures_dir, 'temperature_fields.png'), dpi=200, bbox_inches='tight')
    plt.show()

    fig_2 = plt.figure(2, figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(t, s_star, label='Exact')
    plt.plot(t, s_pred, '--', label='Predicted')
    plt.xlabel(r'$t$')
    plt.ylabel(r'$s(t)$')
    plt.title('Moving Boundary')
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(t, error_s)
    plt.xlabel(r'$t$')
    plt.ylabel(r'$Error$')
    plt.title('Absolute Error')
    plt.yscale('log')
    plt.tight_layout()
    plt.savefig(os.path.join(figures_dir, 'moving_boundary.png'), dpi=200, bbox_inches='tight')
    plt.show()

    alpha_1_list =model.alpha_1_log
    alpha_2_list =model.alpha_2_log
    
    N = len(alpha_1_list)
    
    fig_3 = plt.figure(3, figsize=(7, 5))
    ax = fig_3.add_subplot(111)
    ax.plot(alpha_1_list, label='$k_1$ pred')
    ax.plot(alpha_2_list, label='$k_2$ pred')
    ax.plot(2 * np.ones(N), '--', label='$k_1$ exact', color='C0')
    ax.plot(np.ones(N), '--', label='$k_2$ exact', color='C1')
    ax.set_xlabel('iterations')
    ax.set_ylabel('thermal diffusivity')
    ax.set_xticklabels(('','0','50,000', '100,000', '150,000','200,000'))
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(figures_dir, 'parameter_trajectory.png'), dpi=200, bbox_inches='tight')
    plt.show()
    loss_table = np.column_stack((model.iteration_log, model.loss_total_log, model.loss_bcs_log, model.loss_data_log, model.loss_res_log))
    np.savetxt(os.path.join(results_dir, 'loss.csv'), loss_table, delimiter=',', header='iteration,loss_total,loss_bcs,loss_data,loss_res', comments='')
    parameter_table = np.column_stack((model.iteration_log, np.asarray(model.alpha_1_log).reshape(-1), np.asarray(model.alpha_2_log).reshape(-1)))
    np.savetxt(os.path.join(results_dir, 'parameters.csv'), parameter_table, delimiter=',', header='iteration,alpha_1,alpha_2', comments='')
    adaptive_table = np.column_stack((model.iteration_log, np.asarray(model.adpative_constant_log).reshape(-1)))
    np.savetxt(os.path.join(results_dir, 'adaptive_weight.csv'), adaptive_table, delimiter=',', header='iteration,lambda_data', comments='')
    softadapt_table = np.column_stack((model.iteration_log, np.asarray(model.softadapt_weight_log)))
    np.savetxt(os.path.join(results_dir, 'softadapt_weights.csv'), softadapt_table, delimiter=',', header='iteration,weight_bcs,weight_data,weight_pde', comments='')
    np.savetxt(os.path.join(results_dir, 'relobralo_weights.csv'), softadapt_table, delimiter=',', header='iteration,weight_bcs,weight_data,weight_pde', comments='')
    config_table = np.column_stack((model.iteration_log, np.asarray(model.config_dot_log)))
    np.savetxt(os.path.join(results_dir, 'config_dots.csv'), config_table, delimiter=',', header='iteration,dot_bcs,dot_data,dot_pde', comments='')
    phase_table = np.column_stack((model.iteration_log, model.training_phase_log))
    np.savetxt(os.path.join(results_dir, 'training_phase.csv'), phase_table, delimiter=',', header='iteration,phase_0_relobralo_1_config', comments='')


    
    
    
