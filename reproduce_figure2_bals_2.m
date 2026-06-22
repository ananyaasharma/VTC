function results = reproduce_figure2_bals(outputDir,mcRuns,snrDb,bValues)
% BALS-only implementation of modified Algorithm 2.
% Line 5 uses the complete BALS updates in Equations (13) and (14).

if nargin < 1 || isempty(outputDir)
    outputDir = pwd;
end
if nargin < 2 || isempty(mcRuns)
    mcRuns = 20;
end
if nargin < 3 || isempty(snrDb)
    snrDb = 0:5:30;
end
if nargin < 4 || isempty(bValues)
    bValues = [128 2048];
end

rng(1,'twister');

if ~exist(outputDir,'dir')
    mkdir(outputDir);
end

%% Common parameters

base.c0 = 3e8;
base.fc = 30e9;
base.lambda = base.c0/base.fc;

base.M = 2;
base.Lh = 3;
base.Lu = 2;
base.dh = 150;

base.maxIter = 50;
base.delta = 1e-5;

nmseBals = zeros(numel(bValues),numel(snrDb));
configByB = cell(numel(bValues),1);

fprintf('\nBALS-only Figure 2, MC=%d\n',mcRuns);

%% Monte Carlo simulation

for ib = 1:numel(bValues)

    B = bValues(ib);
    cfg = base;

    % Values are paired serially as clarified by the author.
    if B == 128
        cfg.U = 15;
        cfg.N = 20;
        cfg.S = 50;
        cfg.T = 40;

    elseif B == 2048
        cfg.U = 30;
        cfg.N = 40;
        cfg.S = 100;
        cfg.T = 80;

    else
        error('Only B=128 and B=2048 are defined.');
    end

    configByB{ib} = cfg;

    fprintf('\nB=%d: U=%d, M=%d, N=%d, S=%d, T=%d\n', ...
        B,cfg.U,cfg.M,cfg.N,cfg.S,cfg.T);

    for isnr = 1:numel(snrDb)

        snrLinear = 10^(snrDb(isnr)/10);
        trialNmse = zeros(mcRuns,1);

        for imc = 1:mcRuns

            [Y,X,P,H,F] = generate_received_tensor( ...
                B,cfg,snrLinear);

            [Hhat,Fhat] = bals_eq13_eq14( ...
                Y,X,P,cfg.maxIter,cfg.delta);

            trialNmse(imc) = cascaded_nmse( ...
                F,H,Fhat,Hhat);
        end

        nmseBals(ib,isnr) = mean(trialNmse);

        fprintf(['B=%4d, SNR=%2g dB, BALS NMSE=%.4e, ' ...
            'median=%.4e, max=%.4e\n'], ...
            B,snrDb(isnr),nmseBals(ib,isnr), ...
            median(trialNmse),max(trialNmse));
    end
end

%% Plot

fig = figure( ...
    'Color','w', ...
    'Position',[100 100 620 450]);

for ib = 1:numel(bValues)

    if bValues(ib) == 128
        style = '-o';
    else
        style = '--o';
    end

    semilogy( ...
        snrDb,nmseBals(ib,:),style, ...
        'LineWidth',1.8, ...
        'MarkerSize',6, ...
        'DisplayName', ...
        sprintf('BALS (B = %d)',bValues(ib)));

    hold on;
end

grid on;
box on;

xlabel('SNR (dB)');
ylabel('NMSE');

legend('Location','northeast');

xlim([min(snrDb),max(snrDb)]);

set(gca, ...
    'FontName','Times New Roman', ...
    'FontSize',12);

%% Save outputs

pngPath = fullfile(outputDir,'figure2_bals_only.png');
pdfPath = fullfile(outputDir,'figure2_bals_only.pdf');
matPath = fullfile(outputDir,'figure2_bals_results.mat');

exportgraphics(fig,pngPath,'Resolution',300);
exportgraphics(fig,pdfPath,'ContentType','vector');

results = struct;
results.snrDb = snrDb;
results.bValues = bValues;
results.nmseBals = nmseBals;
results.mcRuns = mcRuns;
results.configByB = configByB;

save(matPath,'-struct','results');

fprintf('\nSaved outputs in:\n%s\n',outputDir);

end


%% Received tensor

function [Y,X,P,H,F] = generate_received_tensor(B,cfg,snrLinear)

H = generate_near_field_H( ...
    B,cfg.N,cfg.Lh,cfg.dh,cfg.lambda);

F = generate_far_field_F( ...
    cfg.N,cfg.M,cfg.U,cfg.Lu);

MU = cfg.M*cfg.U;

% Unit-variance non-orthogonal Gaussian pilots.
% E[abs(X(m,t))^2] = 1.
X = (randn(MU,cfg.T) + 1j*randn(MU,cfg.T))/sqrt(2);

% Truncated, unit-modulus DFT IRS response.
s = (0:cfg.S-1).';
n = 0:cfg.N-1;

P = exp(-1j*2*pi*(s*n)/cfg.S);

% J^T = FX.
Jt = F*X;

Yclean = zeros(B,cfg.T,cfg.S);

for is = 1:cfg.S
    Yclean(:,:,is) = (H .* P(is,:))*Jt;
end

% Complex AWGN with variance 1/SNR.
V = (randn(size(Yclean)) + 1j*randn(size(Yclean))) ...
    / sqrt(2*snrLinear);

Y = Yclean+V;

end


%% Modified Algorithm 2 with BALS updates

function [Hhat,Fhat] = bals_eq13_eq14( ...
    Y,X,P,maxIter,delta)

[B,T,S] = size(Y);
N = size(P,2);

% Initialize J=(FX)^T.
Jhat = (randn(T,N) + 1j*randn(T,N))/sqrt(2);

% Transposed mode-1 unfolding: ST x B.
Y1T = reshape(Y,B,T*S).';

% Transposed mode-2 unfolding: SB x T.
Y2T = reshape( ...
    permute(Y,[2 1 3]), ...
    T,B*S).';

Hhat = zeros(B,N);

for iter = 1:maxIter

    %% Equation (13): update H

    ZH = khatri_rao(P,Jhat);

    % min_H ||Y_(1)'-(P odot J)H'||_F^2
    Hhat = (ZH\Y1T).';

    %% Equation (14): update J=(FX)^T

    ZJ = khatri_rao(P,Hhat);

    % min_J ||Y_(2)'-(P odot H)J'||_F^2
    Jhat = (ZJ\Y2T).';

    %% Algorithm 2 stopping criterion

    % Use the absolute squared reconstruction error specified in
    % Algorithm 2. Do not normalize this value by ||Y||_F^2.
    epsilonR = absolute_reconstruction_error( ...
        Y,Hhat,Jhat,P);

    if epsilonR < delta
        break;
    end
end

% Algorithm 2 line 8:
% F^T = pinv(X^T)J.
Fhat = (pinv(X.')*Jhat).';

end


%% Absolute reconstruction error

function epsilonR = absolute_reconstruction_error(Y,H,J,P)

[~,~,S] = size(Y);

epsilonR = 0;

for is = 1:S

    Yhat = (H .* P(is,:))*J.';

    residual = Y(:,:,is)-Yhat;

    epsilonR = epsilonR+norm(residual,'fro')^2;
end

end


%% Cascaded-channel NMSE

function value = cascaded_nmse(F,H,Fhat,Hhat)
% NMSE of D=F^T odot H without constructing the large D matrix.

A = F.';
C = Fhat.';

numerator = 0;
denominator = 0;

for in = 1:size(H,2)

    a = A(:,in);
    b = H(:,in);

    c = C(:,in);
    d = Hhat(:,in);

    truePower = real((a'*a)*(b'*b));
    estimatedPower = real((c'*c)*(d'*d));

    crossTerm = (a'*c)*(b'*d);

    numerator = numerator ...
        + truePower ...
        + estimatedPower ...
        - 2*real(crossTerm);

    denominator = denominator+truePower;
end

value = max(real(numerator),0) ...
    / max(real(denominator),eps);

end


%% Near-field BS-IRS channel

function H = generate_near_field_H(B,N,Lh,d,lambda)

H = zeros(B,N);

for ell = 1:Lh

    psi = 2*pi*rand;

    alpha = sqrt(B*N/Lh)*exp(-1j*psi);

    thetaB = pi*rand;
    thetaN = pi*rand;
    phiN = 2*pi*rand;

    bB = near_field_ula(B,d,thetaB,lambda);
    bN = near_field_upa(N,d,thetaN,phiN,lambda);

    H = H+alpha*bB*bN';
end

end


%% Far-field IRS-user channels

function F = generate_far_field_F(N,M,U,Lu)

F = zeros(N,M*U);

for iu = 1:U

    Fu = zeros(N,M);

    for ell = 1:Lu

        psi = 2*pi*rand;

        alpha = sqrt(N*M/Lu)*exp(-1j*psi);

        thetaN = pi*rand;
        phiN = 2*pi*rand;
        thetaM = pi*rand;

        aN = far_field_upa(N,thetaN,phiN);
        aM = far_field_ula(M,thetaM);

        Fu = Fu+alpha*aN*aM';
    end

    columns = (iu-1)*M+(1:M);

    F(:,columns) = Fu;
end

end


%% Khatri-Rao product

function KR = khatri_rao(A,B)

if size(A,2) ~= size(B,2)
    error('Khatri-Rao inputs must have equal column counts.');
end

R = size(A,2);

KR = zeros( ...
    size(A,1)*size(B,1),R, ...
    'like',A+B(1,:));

for ir = 1:R
    KR(:,ir) = kron(A(:,ir),B(:,ir));
end

end


%% Far-field ULA response

function a = far_field_ula(N,theta)

n = (0:N-1).';

a = exp(1j*pi*n*sin(theta))/sqrt(N);

end


%% Far-field UPA response

function a = far_field_upa(N,theta,phi)

[Nh,Nv] = array_dimensions(N);

a = zeros(N,1);
index = 1;

for ih = 0:Nh-1
    for iv = 0:Nv-1

        phase = pi*( ...
            ih*sin(theta)*cos(phi) ...
            + iv*sin(theta)*sin(phi));

        a(index) = exp(1j*phase);

        index = index+1;
    end
end

a = a/sqrt(N);

end


%% Near-field ULA response

function b = near_field_ula(N,d,theta,lambda)

n = (1:N).';

x = lambda/2*(n-(N+1)/2);

delta = ...
    -sin(theta)*x ...
    + ((1-sin(theta)^2)/(2*d))*x.^2;

pathDistance = d+delta;

u = exp(-1j*2*pi/lambda*pathDistance) ...
    ./ pathDistance;

b = u/norm(u);

end


%% Near-field UPA response

function b = near_field_upa(N,d,theta,phi,lambda)

[Nh,Nv] = array_dimensions(N);

u = zeros(N,1);
index = 1;

for ih = 1:Nh
    for iv = 1:Nv

        x = lambda/2*(ih-(Nh+1)/2);
        y = lambda/2*(iv-(Nv+1)/2);

        delta = ...
            -sin(theta)*cos(phi)*x ...
            -sin(theta)*sin(phi)*y ...
            + ((1-sin(theta)^2*cos(phi)^2)/(2*d))*x^2 ...
            + ((1-sin(theta)^2*sin(phi)^2)/(2*d))*y^2 ...
            - ((sin(theta)^2*cos(phi)*sin(phi))/d)*x*y;

        pathDistance = d+delta;

        u(index) = ...
            exp(-1j*2*pi/lambda*pathDistance) ...
            / pathDistance;

        index = index+1;
    end
end

b = u/norm(u);

end


%% UPA dimensions

function [Nh,Nv] = array_dimensions(N)

Nv = floor(sqrt(N));

while mod(N,Nv) ~= 0
    Nv = Nv-1;
end

Nh = N/Nv;

end