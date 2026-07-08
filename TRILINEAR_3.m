% TALS_UNKNOWN_IRS_PHASE_VTC_EXTENSION
% Complete self-contained MATLAB simulation for RIS-assisted MIMO channel
% estimation with UNKNOWN IRS phase response using Tensor ALS (TALS).
%
% Tensor model:
%   Y = [[H,J,P]] + N
%
% Dimensions used throughout this file:
%   H in C^(B x N)
%   J in C^(T x N)
%   P in C^(S x N)
%   Y in C^(B x T x S)
%
% VTC-consistent equivalent factor:
%   F in C^(N x MU), X in C^(MU x T)
%   J = (F*X).' in C^(T x N)
%   Fhat = Jhat.'*pinv(X)
%
% The near-field H generator and far-field F generator follow the VTC BALS
% reference style. Tensor Toolbox is not used.

clear; clc; close all;

%% ----------------------- Simulation parameters ------------------------
B = 128;                 % Mode-1 dimension / BS-side channel dimension
N = 40;                  % RIS elements / tensor rank
S = 100;                 % IRS phase configurations / Mode-3 dimension
T = 80;                  % Pilot observations / Mode-2 dimension
MC = 1;                % Monte Carlo realizations
maxIter = 200;           % Maximum TALS iterations
tol = 1e-8;              % Relative residual-change tolerance
reg = 1e-10;             % Tikhonov regularization for LS Gram matrices
numStarts = 3;           % Warm start + random starts for ALS robustness
SNR_dB = 0:5:30;         % SNR grid

% VTC channel parameters.
c0 = 3e8;
fc = 30e9;
lambda = c0/fc;
Lh = 3;
Lu = 2;
dh = 150;

% VTC user/pilot dimensions. MU = M*U is the row dimension of X.
M = 2;
U = 30;
MU = M*U;

rng(1,'twister');

NMSE_H = zeros(numel(SNR_dB),1);
NMSE_F = zeros(numel(SNR_dB),1);
NMSE_P = zeros(numel(SNR_dB),1);
NMSE_TALS = zeros(numel(SNR_dB),1);
meanResidualTrace = nan(numel(SNR_dB),maxIter);
unitModulusError = zeros(numel(SNR_dB),1);
exactFRecoveryError = zeros(numel(SNR_dB),1);

% Common random numbers across SNR make each SNR point use the same channel,
% pilot, IRS phase, initialization pool, and noise direction for each MC
% index. Only the noise power changes with SNR.
mcSeeds = 100000 + (1:MC);

% SNR continuation: the best estimate from the previous lower SNR is used
% as the first initialization at the next SNR for the same MC realization.
warmStartH = cell(MC,1);
warmStartJ = cell(MC,1);
warmStartP = cell(MC,1);

fprintf('TALS unknown-P simulation: B=%d, N=%d, S=%d, T=%d, MC=%d\n', ...
    B,N,S,T,MC);

%% ----------------------- Monte Carlo simulation -----------------------
for isnr = 1:numel(SNR_dB)
    snrLinear = 10^(SNR_dB(isnr)/10);

    nmseH_mc = zeros(MC,1);
    nmseF_mc = zeros(MC,1);
    nmseP_mc = zeros(MC,1);
    nmseTals_mc = zeros(MC,1);
    residualTrace_mc = nan(MC,maxIter);
    unitErr_mc = zeros(MC,1);
    exactFErr_mc = zeros(MC,1);

    fprintf('SNR = %2d dB\n',SNR_dB(isnr));

    for imc = 1:MC
        rng(mcSeeds(imc),'twister');

        %% Generate VTC-style channels
        H = generate_near_field_H(B,N,Lh,dh,lambda);    % B x N
        F = generate_far_field_F(N,M,U,Lu);             % N x MU

        %% Generate VTC-style pilots and unknown IRS phase response
        X = (randn(MU,T) + 1j*randn(MU,T))/sqrt(2);     % MU x T
        J = (F*X).';                                    % T x N
        P = exp(1j*2*pi*rand(S,N));                     % S x N

        %% Construct received tensor Y = [[H,J,P]] + N
        Y_clean = tensor_reconstruct(H,J,P);            % B x T x S
        signalPower = mean(abs(Y_clean(:)).^2);
        noisePower = signalPower/snrLinear;
        Noise = sqrt(noisePower/2) * ...
            (randn(size(Y_clean)) + 1j*randn(size(Y_clean)));
        Y = Y_clean + Noise;

        %% Manual mode unfoldings
        Y1 = mode1_unfold(Y);                           % B x (T*S)
        Y2 = mode2_unfold(Y);                           % T x (B*S)
        Y3 = mode3_unfold(Y);                           % S x (B*T)

        %% Multi-start TALS
        bestResidual = inf;
        bestHhat = [];
        bestJhat = [];
        bestPhat = [];
        bestTrace = nan(1,maxIter);

        for istart = 1:numStarts
            if istart == 1 && ~isempty(warmStartH{imc})
                Hhat = warmStartH{imc};
                Jhat = warmStartJ{imc};
                Phat = warmStartP{imc};
            else
                Hhat = randn(B,N) + 1j*randn(B,N);
                Jhat = randn(T,N) + 1j*randn(T,N);
                Phat = exp(1j*2*pi*rand(S,N));
            end

            residualTrace = nan(1,maxIter);
            previousResidual = inf;
            startBestResidual = inf;
            startBestH = Hhat;
            startBestJ = Jhat;
            startBestP = Phat;

            %% ------------------------ TALS loop ------------------------
            for iter = 1:maxIter
                % Update H from Mode-1:
                % Y_(1) = H(P odot J)^T
                AH = khatri_rao(Phat,Jhat);             % (S*T) x N
                Hhat = Y1*conj(AH)/(AH.'*conj(AH) + reg*eye(N));

                % Update J from Mode-2:
                % Y_(2) = J(P odot H)^T
                AJ = khatri_rao(Phat,Hhat);             % (S*B) x N
                Jhat = Y2*conj(AJ)/(AJ.'*conj(AJ) + reg*eye(N));

                % Update P from Mode-3:
                % Y_(3) = P(J odot H)^T
                AP = khatri_rao(Jhat,Hhat);             % (T*B) x N
                Phat = Y3*conj(AP)/(AP.'*conj(AP) + reg*eye(N));

                % Unit-modulus IRS phase projection. H and J keep their
                % LS-estimated amplitudes; do not absorb scale into P and
                % then discard it.
                Phat = exp(1j*angle(Phat));

                % Residual and best-iterate selection.
                Yhat = tensor_reconstruct(Hhat,Jhat,Phat);
                residual = norm(Y(:)-Yhat(:))/max(norm(Y(:)),eps);
                residualTrace(iter) = residual;

                if residual < startBestResidual
                    startBestResidual = residual;
                    startBestH = Hhat;
                    startBestJ = Jhat;
                    startBestP = Phat;
                end

                relChange = abs(previousResidual-residual) / ...
                    max(previousResidual,eps);
                if residual < tol || relChange < tol
                    break;
                end
                previousResidual = residual;
            end

            if startBestResidual < bestResidual
                bestResidual = startBestResidual;
                bestHhat = startBestH;
                bestJhat = startBestJ;
                bestPhat = startBestP;
                bestTrace = residualTrace;
            end
        end

        %% Recover F and evaluate NMSEs
        Hhat = bestHhat;
        Jhat = bestJhat;
        Phat = bestPhat;

        warmStartH{imc} = Hhat;
        warmStartJ{imc} = Jhat;
        warmStartP{imc} = Phat;

        [Hali,Jali,Pali] = align_factors_to_truth(H,J,P,Hhat,Jhat,Phat);
        Fali = Jali.'*pinv(X);                         % N x MU

        nmseH_mc(imc) = norm(H(:)-Hali(:))^2/max(norm(H(:))^2,eps);
        nmseF_mc(imc) = norm(F(:)-Fali(:))^2/max(norm(F(:))^2,eps);
        nmseP_mc(imc) = norm(P(:)-Pali(:))^2/max(norm(P(:))^2,eps);

        % Effective cascaded channel/tensor NMSE:
        % G = [[H,J,P]], Ghat = [[Hhat,Jhat,Phat]].
        nmseTals_mc(imc) = effective_channel_nmse(H,J,P,Hali,Jali,Pali);

        residualTrace_mc(imc,:) = bestTrace;
        unitErr_mc(imc) = max(abs(abs(Phat(:))-1));

        F_from_J = J.'*pinv(X);
        exactFErr_mc(imc) = norm(F(:)-F_from_J(:))^2/max(norm(F(:))^2,eps);
    end

    NMSE_H(isnr) = mean(nmseH_mc);
    NMSE_F(isnr) = mean(nmseF_mc);
    NMSE_P(isnr) = mean(nmseP_mc);
    NMSE_TALS(isnr) = mean(nmseTals_mc);
    meanResidualTrace(isnr,:) = mean(residualTrace_mc,1,'omitnan');
    unitModulusError(isnr) = mean(unitErr_mc);
    exactFRecoveryError(isnr) = mean(exactFErr_mc);

    fprintf('  NMSE(TRILINEAR BALS)=%.3e | H=%.3e, F=%.3e, P=%.3e\n', ...
        NMSE_TALS(isnr),NMSE_H(isnr),NMSE_F(isnr),NMSE_P(isnr));
end

%% -------------------------- Validation checks --------------------------
fprintf('\nValidation checks\n');
fprintf('1) NMSE(TRILINEAR BALS) from 0 dB to 30 dB: %.3e -> %.3e\n', ...
    NMSE_TALS(1),NMSE_TALS(end));
fprintf('2) Residual trend at highest SNR: %.3e -> %.3e\n', ...
    first_finite(meanResidualTrace(end,:)),last_finite(meanResidualTrace(end,:)));
fprintf('3) Mean unit-modulus violation of P estimate: %.3e\n', ...
    mean(unitModulusError));
fprintf('4) Mean exact F recovery error from generated J: %.3e\n', ...
    mean(exactFRecoveryError));

%% ------------------------------- Figure --------------------------------
figure('Color','w');
semilogy(SNR_dB,NMSE_TALS,'-o','LineWidth',1.8,'MarkerSize',7);
grid on; box on;
xlabel('SNR (dB)');
ylabel('NMSE');
legend('NMSE(TRILINEAR BALS)','Location','southwest');
title('TALS with Unknown IRS Phase Response');

%% --------------------------- Helper functions ---------------------------

function KR = khatri_rao(A,B)
% Column-wise Khatri-Rao product A odot B.
    if size(A,2) ~= size(B,2)
        error('khatri_rao:ColumnMismatch', ...
            'Inputs must have the same number of columns.');
    end
    R = size(A,2);
    KR = zeros(size(A,1)*size(B,1),R,'like',A+B(1,:));
    for r = 1:R
        KR(:,r) = kron(A(:,r),B(:,r));
    end
end

function Y1 = mode1_unfold(Y)
% Mode-1 unfolding compatible with Y_(1) = H(P odot J)^T.
    [B,T,S] = size(Y);
    Y1 = reshape(Y,B,T*S);
end

function Y2 = mode2_unfold(Y)
% Mode-2 unfolding compatible with Y_(2) = J(P odot H)^T.
    [B,T,S] = size(Y);
    Y2 = reshape(permute(Y,[2 1 3]),T,B*S);
end

function Y3 = mode3_unfold(Y)
% Mode-3 unfolding compatible with Y_(3) = P(J odot H)^T.
    [B,T,S] = size(Y);
    Y3 = reshape(permute(Y,[3 1 2]),S,B*T);
end

function Y = tensor_reconstruct(H,J,P)
% Manual CP tensor reconstruction Y = [[H,J,P]].
    B = size(H,1);
    T = size(J,1);
    S = size(P,1);
    R = size(H,2);
    Y = zeros(B,T,S);
    for r = 1:R
        Y = Y + reshape(H(:,r),B,1,1).* ...
            reshape(J(:,r),1,T,1).*reshape(P(:,r),1,1,S);
    end
end

function value = effective_channel_nmse(H,J,P,Hhat,Jhat,Phat)
% NMSE of the effective cascaded channel tensor G = [[H,J,P]].
    G = tensor_reconstruct(H,J,P);
    Ghat = tensor_reconstruct(Hhat,Jhat,Phat);
    value = norm(G(:)-Ghat(:))^2/max(norm(G(:))^2,eps);
end

function [Hali,Jali,Pali] = align_factors_to_truth(H,J,P,Hhat,Jhat,Phat)
% Resolve CP permutation and phase/scaling ambiguity for diagnostic NMSEs.
    R = size(H,2);
    score = abs(normalized_inner(H,Hhat)) + ...
        abs(normalized_inner(J,Jhat)) + abs(normalized_inner(P,Phat));
    perm = greedy_assignment(score);

    Hali = Hhat(:,perm);
    Jali = Jhat(:,perm);
    Pali = Phat(:,perm);

    for r = 1:R
        alpha = (Hali(:,r)'*H(:,r))/(Hali(:,r)'*Hali(:,r) + eps);
        Hali(:,r) = alpha*Hali(:,r);

        beta = (Jali(:,r)'*J(:,r))/(Jali(:,r)'*Jali(:,r) + eps);
        Jali(:,r) = beta*Jali(:,r);

        gamma = 1/(alpha*beta + eps);
        Pali(:,r) = gamma*Pali(:,r);
        Pali(:,r) = exp(1j*angle(Pali(:,r)));

        eta = angle(Pali(:,r)'*P(:,r));
        Pali(:,r) = Pali(:,r)*exp(1j*eta);
    end
end

function C = normalized_inner(A,B)
% Pairwise normalized complex inner products between columns.
    A = A./max(vecnorm(A),eps);
    B = B./max(vecnorm(B),eps);
    C = A'*B;
end

function perm = greedy_assignment(score)
% Greedy one-to-one column assignment.
    R = size(score,1);
    perm = zeros(1,R);
    used = false(1,R);
    for r = 1:R
        row = score(r,:);
        row(used) = -inf;
        [~,idx] = max(row);
        perm(r) = idx;
        used(idx) = true;
    end
end

function H = generate_near_field_H(B,N,Lh,d,lambda)
% VTC near-field geometric channel.
    H = zeros(B,N);
    for ell = 1:Lh
        alpha = sqrt(B*N/Lh)*exp(-1j*2*pi*rand);
        thetaB = pi*rand;
        thetaN = pi*rand;
        phiN = 2*pi*rand;
        bB = near_field_ula(B,d,thetaB,lambda);
        bN = near_field_upa(N,d,thetaN,phiN,lambda);
        H = H + alpha*bB*bN';
    end
end

function F = generate_far_field_F(N,M,U,Lu)
% VTC far-field geometric channel.
    F = zeros(N,M*U);
    for iu = 1:U
        Fu = zeros(N,M);
        for ell = 1:Lu
            alpha = sqrt(N*M/Lu)*exp(-1j*2*pi*rand);
            aN = far_field_upa(N,pi*rand,2*pi*rand);
            aM = far_field_ula(M,pi*rand);
            Fu = Fu + alpha*aN*aM';
        end
        F(:,(iu-1)*M+(1:M)) = Fu;
    end
end

function a = far_field_ula(N,theta)
% VTC far-field ULA response.
    n = (0:N-1).';
    a = exp(1j*pi*n*sin(theta))/sqrt(N);
end

function a = far_field_upa(N,theta,phi)
% VTC far-field UPA response.
    [Nh,Nv] = array_dims(N);
    [h,v] = ndgrid(0:Nh-1,0:Nv-1);
    phase = pi*(h*sin(theta)*cos(phi) + v*sin(theta)*sin(phi));
    a = exp(1j*phase(:))/sqrt(N);
end

function b = near_field_ula(N,d,theta,lambda)
% VTC near-field ULA response.
    n = (1:N).';
    x = lambda/2*(n-(N+1)/2);
    delta = -sin(theta)*x + ((1-sin(theta)^2)/(2*d))*x.^2;
    pathDistance = d + delta;
    u = exp(-1j*2*pi/lambda*pathDistance)./pathDistance;
    b = u/norm(u);
end

function b = near_field_upa(N,d,theta,phi,lambda)
% VTC near-field UPA response.
    [Nh,Nv] = array_dims(N);
    [h,v] = ndgrid(1:Nh,1:Nv);
    x = lambda/2*(h-(Nh+1)/2);
    y = lambda/2*(v-(Nv+1)/2);
    delta = -sin(theta)*cos(phi).*x - sin(theta)*sin(phi).*y ...
        + ((1-sin(theta)^2*cos(phi)^2)/(2*d)).*x.^2 ...
        + ((1-sin(theta)^2*sin(phi)^2)/(2*d)).*y.^2 ...
        - ((sin(theta)^2*cos(phi)*sin(phi))/d).*x.*y;
    pathDistance = d + delta;
    u = exp(-1j*2*pi/lambda*pathDistance)./pathDistance;
    b = u(:)/norm(u(:));
end

function [Nh,Nv] = array_dims(N)
% Near-square UPA dimensions.
    Nv = floor(sqrt(N));
    while mod(N,Nv) ~= 0
        Nv = Nv - 1;
    end
    Nh = N/Nv;
end

function x = first_finite(v)
% First finite value in a vector.
    idx = find(isfinite(v),1,'first');
    if isempty(idx)
        x = NaN;
    else
        x = v(idx);
    end
end

function x = last_finite(v)
% Last finite value in a vector.
    idx = find(isfinite(v),1,'last');
    if isempty(idx)
        x = NaN;
    else
        x = v(idx);
    end
end
