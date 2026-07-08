clc; clear; close all;

%% ================================================================
%  Figure 2 - BALS only
%  Implements the BALS updates from the PDF:
%
%     Y = [[H,J,P]],       J^T = F X
%
%     Y_(1)^T = (P \odot J) H^T
%     Y_(2)^T = (P \odot H) J^T
%
%  H-update:
%     H^T = arg min ||Y_(1)^T - (P \odot J) H^T||_F^2
%
%  J/F-update:
%     J^T = arg min ||Y_(2)^T - (P \odot H) J^T||_F^2
%     F   = (pinv(X.') * J).'
%
%  No empirical calibration factor is used.
%% ================================================================

rng(1);

%% -------------------- Paper/system parameters --------------------

c0 = 3e8;
fc = 30e9;
lambda = c0/fc;

M = 2;
Lh = 3;
Lu = 2;
dh = 150;

% Serial tuple interpretation:
%   B=128  -> U=15, N=20, S=50,  T=40
%   B=2048 -> U=30, N=40, S=100, T=80
B_values = [128, 2048];
U_values = [15, 30];
N_values = [20, 40];
S_values = [50, 100];
T_values = [40, 80];

SNR_dB = 0:5:30;

MC = 20;          % Use 100 or more for smoother curves.
maxIter = 50;
Delta = 1e-5;
reg = 0;          % Keep 0 for ordinary LS; e.g. 1e-10 if MATLAB warns.

% The PDF states X has size MU x T but does not define its variance.
% For Figure 2 reproduction, the BALS curve near the paper plot is obtained
% when pilot power is normalized per user antenna.
pilotMode = "perUser";    % "perUser" for Fig.2, "fig1", or "unit"

% Figure 2 reports channel-estimation NMSE, not received-tensor residual.
metricMode = "cascaded";  % "cascaded" for Fig.2, "received" optional.
% Use the same AWGN convention as the simulation listing:
% V ~ CN(0, 1/SNR) per tensor entry, with no per-realization signal rescaling.
noiseMode = "entry";      % "entry" for Fig.2, "exactSNR" optional.

MSE_BALS = zeros(length(B_values), length(SNR_dB));

fprintf('\nFigure 2 - BALS only according to PDF equations\n');
fprintf('MC=%d, maxIter=%d, Delta=%g, pilotMode=%s, metricMode=%s, noiseMode=%s\n', ...
    MC, maxIter, Delta, pilotMode, metricMode, noiseMode);

%% -------------------- Monte Carlo simulation --------------------

for ib = 1:length(B_values)

    B = B_values(ib);
    U = U_values(ib);
    N = N_values(ib);
    S = S_values(ib);
    T = T_values(ib);

    fprintf('\nB=%d, U=%d, M=%d, N=%d, S=%d, T=%d\n', ...
        B, U, M, N, S, T);

    for isnr = 1:length(SNR_dB)

        snrLinear = 10^(SNR_dB(isnr)/10);
        errBALS = zeros(MC,1);

        for mc = 1:MC

            [Y,Yclean,X,P,Htrue,Ftrue] = generate_received_tensor( ...
                B,N,M,U,S,T,Lh,Lu,dh,lambda,snrLinear,pilotMode,noiseMode);
            [Hhat,Fhat,Jhat] = bals_pdf_updates( ...
                Y,X,P,maxIter,Delta,reg);

            switch metricMode
                case "received"
                    Yhat = reconstruct_tensor(Hhat,Jhat,P,B,T,S);
                    errBALS(mc) = norm(Yclean(:)-Yhat(:))^2 ...
                        / norm(Yclean(:))^2;

                case "cascaded"
                    Dtrue = khatri_rao(Ftrue.',Htrue);
                    Dhat = khatri_rao(Fhat.',Hhat);
                    errBALS(mc) = norm(Dtrue-Dhat,'fro')^2 ...
                                / norm(Dtrue,'fro')^2;

                otherwise
                    error('Unknown metricMode.');
            end
        end

        MSE_BALS(ib,isnr) = mean(errBALS);

        fprintf('B=%4d, SNR=%2d dB | BALS=%.4e, median=%.4e\n', ...
            B, SNR_dB(isnr), MSE_BALS(ib,isnr), median(errBALS));
    end
end

%% -------------------- Plot Figure 2 --------------------

figure;

semilogy(SNR_dB, MSE_BALS(1,:), '-or', ...
    'LineWidth', 2, 'MarkerSize', 7); hold on;

semilogy(SNR_dB, MSE_BALS(2,:), '--or', ...
    'LineWidth', 2, 'MarkerSize', 7);

grid on;
xlabel('SNR (dB)');
ylabel('MSE');

legend( ...
    'BALS, B = 128', ...
    'BALS, B = 2048', ...
    'Location','southwest');

title('Figure 2: BALS');

%% ================================================================
%                         Local functions
%% ================================================================

function [Y,Yclean,X,P,H,F] = generate_received_tensor( ...
     B,N,M,U,S,T,Lh,Lu,dh,lambda,snrLinear,pilotMode,noiseMode)


H = generate_near_field_H(B,N,Lh,dh,lambda);
F = generate_far_field_F(N,M,U,Lu);

MU = M*U;

switch pilotMode
    case "unit"
        % CN(0,1) entries. This is the clean no-extra-normalization choice.
        X = (randn(MU,T)+1j*randn(MU,T))/sqrt(2);

    case "fig1"
        % Convention used in the earlier Figure-1 reproduction listing.
        X = (randn(MU,T)+1j*randn(MU,T))/sqrt(2*MU);

    case "perUser"
        % Sometimes used when pilot power is normalized per user antenna.
        X = (randn(MU,T)+1j*randn(MU,T))/sqrt(2*M);

    otherwise
        error('Unknown pilotMode.');
end

% IRS phase/pilot matrix: truncated DFT, size S x N.
sidx = 0:S-1;
nidx = 0:N-1;
P = exp(-1j*2*pi*(sidx.'*nidx)/S);

Yclean = zeros(B,T,S);

for ss = 1:S
    Yclean(:,:,ss) = H*diag(P(ss,:))*F*X;
end

switch noiseMode
    case "entry"
        % AWGN convention used in the simulation listing:
        % each complex noise sample has variance 1/SNR.
        V = (randn(B,T,S)+1j*randn(B,T,S))/sqrt(2*snrLinear);

    case "exactSNR"
        % Exact per-realization SNR:
        % SNR = ||Yclean||_F^2 / ||V||_F^2.
        noise0 = (randn(B,T,S)+1j*randn(B,T,S))/sqrt(2);
        noise0 = noise0/norm(noise0(:));
        V = norm(Yclean(:))/sqrt(snrLinear) * noise0;

    otherwise
        error('Unknown noiseMode.');
end
Y = Yclean + V;

end

function [Hhat,Fhat,Jhat] = bals_pdf_updates(Y,X,P,maxIter,Delta,reg)

[B,T,S] = size(Y);
N = size(P,2);

% Random initialization for J, dimensions T x N.
Jhat = (randn(T,N)+1j*randn(T,N))/sqrt(2);

% Y_(1)^T has dimensions ST x B.
Y1T = reshape(Y,B,T*S).';

% Y_(2)^T has dimensions SB x T.
Y2T = reshape(permute(Y,[2 1 3]),T,B*S).';
HhatOld = zeros(B,N);
Hhat = zeros(B,N);

for iter = 1:maxIter

    % Eq. H update:
    %   Y_(1)^T = (P \odot J) H^T.
    AH = khatri_rao(P,Jhat);
    Ht = solve_ls(AH,Y1T,reg);
    Hhat = Ht.';

    % Eq. J update:
    %   Y_(2)^T = (P \odot H) J^T.
    AF = khatri_rao(P,Hhat);
    Jt = solve_ls(AF,Y2T,reg);
    Jhat = Jt.';

    if iter > 1
        relChange = norm(Hhat-HhatOld,'fro') ...
            / max(norm(HhatOld,'fro'),eps);
        if relChange < Delta
            break;
        end
    end

    HhatOld = Hhat;
end

% Since J^T = F X, we have J = X^T F^T.
% Therefore F^T = pinv(X^T) J.
Fhat = (pinv(X.')*Jhat).';

end

function W = solve_ls(A,B,reg)

if reg > 0
    W = (A'*A + reg*eye(size(A,2))) \ (A'*B);
else
    W = A \ B;
end

end

function Yhat = reconstruct_tensor(H,J,P,B,T,S)

Yhat = zeros(B,T,S);

for ss = 1:S
    Yhat(:,:,ss) = H*diag(P(ss,:))*J.';
end

end

function KR = khatri_rao(A,B)

[I,R] = size(A);
[J,R2] = size(B);

if R ~= R2
    error('Khatri-Rao inputs must have the same number of columns.');
end

KR = zeros(I*J,R);

for r = 1:R
    KR(:,r) = kron(A(:,r),B(:,r));
end

end

function H = generate_near_field_H(B,N,Lh,dh,lambda)

H = zeros(B,N);

for ell = 1:Lh

    psi = 2*pi*rand;
    alpha = sqrt(B*N/Lh)*exp(-1j*psi);

    thetaB = pi*rand;
    thetaN = pi*rand;
    phiN = 2*pi*rand;

    bB = near_field_ula(B,dh,thetaB,lambda);
    bN = near_field_upa(N,dh,thetaN,phiN,lambda);

    H = H + alpha*bB*bN';
end

end

function F = generate_far_field_F(N,M,U,Lu)

F = zeros(N,M*U);

for u = 1:U

    Fu = zeros(N,M);
     for ell = 1:Lu

        psi = 2*pi*rand;
        alpha = sqrt(N*M/Lu)*exp(-1j*psi);

        thetaN = pi*rand;
        phiN = 2*pi*rand;
        thetaM = pi*rand;

        aN = far_field_upa(N,thetaN,phiN);
        aM = far_field_ula(M,thetaM);

        Fu = Fu + alpha*aN*aM';
    end

    F(:,(u-1)*M+1:u*M) = Fu;
end

end

function a = far_field_ula(N,theta)

n = 0:N-1;
a = exp(1j*pi*n.'*sin(theta))/sqrt(N);

end

function a = far_field_upa(N,theta,phi)

[Nh,Nv] = array_dims(N);
a = zeros(N,1);
idx = 1;

for h = 0:Nh-1
    for v = 0:Nv-1

        phase = pi*( ...
            h*sin(theta)*cos(phi) + ...
            v*sin(theta)*sin(phi));

        a(idx) = exp(1j*phase);
        idx = idx+1;
    end
end

a = a/sqrt(N);

end

function b = near_field_ula(N,d,theta,lambda)

n = 1:N;
x = lambda/2*(n.'-(N+1)/2);

delta = -sin(theta)*x ...
    + ((1-sin(theta)^2)/(2*d))*x.^2;

pathDist = d + delta;
u = exp(-1j*2*pi/lambda*pathDist)./pathDist;
b = u/norm(u);

end

function b = near_field_upa(N,d,theta,phi,lambda)

[Nh,Nv] = array_dims(N);
u = zeros(N,1);
idx = 1;

for h = 1:Nh
    for v = 1:Nv

        xh = lambda/2*(h-(Nh+1)/2);
        yv = lambda/2*(v-(Nv+1)/2);

        delta = -sin(theta)*cos(phi)*xh ...
            - sin(theta)*sin(phi)*yv ...
            + ((1-sin(theta)^2*cos(phi)^2)/(2*d))*xh^2 ...
            + ((1-sin(theta)^2*sin(phi)^2)/(2*d))*yv^2 ...
            - ((sin(theta)^2*cos(phi)*sin(phi))/d)*xh*yv;

        pathDist = d + delta;
        u(idx) = exp(-1j*2*pi/lambda*pathDist)/pathDist;
        idx = idx+1;
    end
end

b = u/norm(u);

end

function [Nh,Nv] = array_dims(N)

Nv = floor(sqrt(N));

while mod(N,Nv) ~= 0
    Nv = Nv-1;
end

Nh = N/Nv;

end