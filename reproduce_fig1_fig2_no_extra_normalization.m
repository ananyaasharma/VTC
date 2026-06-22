function results = reproduce_fig1_fig2_no_extra_normalization(outputDir,mcRuns,snrDb)
% Reproduce VTC Figures 1 and 2 without empirical/extra normalization.
% X entries are CN(0,1), V entries are CN(0,1/SNR), and P is unit modulus.

if nargin < 1 || isempty(outputDir), outputDir = fileparts(mfilename('fullpath')); end
if nargin < 2 || isempty(mcRuns), mcRuns = 20; end
if nargin < 3 || isempty(snrDb), snrDb = 0:5:30; end
if ~exist(outputDir,'dir'), mkdir(outputDir); end
rng(1,'twister');

base.c0 = 3e8; base.fc = 30e9; base.lambda = base.c0/base.fc;
base.M = 2; base.Lh = 3; base.Lu = 2; base.dh = 150;
base.maxIter = 50; base.delta = 1e-5;

%% Figure 1: LS and BALS
cfg1 = base;
cfg1.B = 128; cfg1.U = 30; cfg1.N = 40; cfg1.S = 100; cfg1.T = 80;
nmseLS = zeros(size(snrDb)); nmseBals1 = zeros(size(snrDb));
fprintf('\nFigure 1: B=%d U=%d M=%d N=%d S=%d T=%d MC=%d\n', ...
    cfg1.B,cfg1.U,cfg1.M,cfg1.N,cfg1.S,cfg1.T,mcRuns);
for isnr = 1:numel(snrDb)
    rho = 10^(snrDb(isnr)/10);
    eLS = zeros(mcRuns,1); eB = zeros(mcRuns,1);
    for imc = 1:mcRuns
        [Y,X,P,H,F] = received_tensor(cfg1,rho);
        Dtrue = khatri_rao(F.',H);
        Dls = ls_eq10(Y,X,P);
        [Hb,Fb] = bals_eq13_eq14(Y,X,P,cfg1.maxIter,cfg1.delta);
        eLS(imc) = norm(Dtrue-Dls,'fro')^2/norm(Dtrue,'fro')^2;
        eB(imc) = cascaded_nmse(F,H,Fb,Hb);
    end
    nmseLS(isnr)=mean(eLS); nmseBals1(isnr)=mean(eB);
    fprintf('SNR=%2g dB LS=%.4e BALS=%.4e\n',snrDb(isnr),nmseLS(isnr),nmseBals1(isnr));
end

f1=figure('Color','w');
semilogy(snrDb,nmseLS,'-o','LineWidth',1.8); hold on;
semilogy(snrDb,nmseBals1,'-s','LineWidth',1.8);
grid on; box on; xlabel('SNR (dB)'); ylabel('NMSE');
legend('LS','BALS','Location','southwest'); title('Figure 1: LS and BALS');
exportgraphics(f1,fullfile(outputDir,'figure1_no_extra_normalization.png'),'Resolution',300);
exportgraphics(f1,fullfile(outputDir,'figure1_no_extra_normalization.pdf'),'ContentType','vector');

%% Figure 2: BALS only, tuples used serially
Blist = [128 2048]; nmseBals2 = zeros(2,numel(snrDb)); cfg2 = cell(2,1);
for ib = 1:2
    c = base; c.B = Blist(ib);
    if ib==1
        c.U=15; c.N=20; c.S=50; c.T=40;
    else
        c.U=30; c.N=40; c.S=100; c.T=80;
    end
    cfg2{ib}=c;
    fprintf('\nFigure 2: B=%d U=%d M=%d N=%d S=%d T=%d MC=%d\n', ...
        c.B,c.U,c.M,c.N,c.S,c.T,mcRuns);
    for isnr=1:numel(snrDb)
        rho=10^(snrDb(isnr)/10); e=zeros(mcRuns,1);
        for imc=1:mcRuns
            [Y,X,P,H,F]=received_tensor(c,rho);
            [Hb,Fb]=bals_eq13_eq14(Y,X,P,c.maxIter,c.delta);
            e(imc)=cascaded_nmse(F,H,Fb,Hb);
        end
        nmseBals2(ib,isnr)=mean(e);
        fprintf('B=%4d SNR=%2g dB BALS=%.4e median=%.4e max=%.4e\n', ...
            c.B,snrDb(isnr),mean(e),median(e),max(e));
    end
end

f2=figure('Color','w');
semilogy(snrDb,nmseBals2(1,:),'-o','LineWidth',1.8); hold on;
semilogy(snrDb,nmseBals2(2,:),'--o','LineWidth',1.8);
grid on; box on; xlabel('SNR (dB)'); ylabel('NMSE');
legend('BALS (B = 128)','BALS (B = 2048)','Location','northeast');
title('Figure 2: BALS only');
exportgraphics(f2,fullfile(outputDir,'figure2_no_extra_normalization.png'),'Resolution',300);
exportgraphics(f2,fullfile(outputDir,'figure2_no_extra_normalization.pdf'),'ContentType','vector');

results=struct('snrDb',snrDb,'mcRuns',mcRuns,'figure1LS',nmseLS, ...
    'figure1BALS',nmseBals1,'figure2BALS',nmseBals2,'figure1Config',cfg1, ...
    'figure2Configs',{cfg2});
save(fullfile(outputDir,'fig1_fig2_no_extra_normalization.mat'),'-struct','results');
end

function [Y,X,P,H,F]=received_tensor(c,rho)
H=near_H(c.B,c.N,c.Lh,c.dh,c.lambda); F=far_F(c.N,c.M,c.U,c.Lu);
MU=c.M*c.U;
% CN(0,1) pilots: sqrt(2) only defines unit complex variance.
X=(randn(MU,c.T)+1j*randn(MU,c.T))/sqrt(2);
s=(0:c.S-1).'; n=0:c.N-1; P=exp(-1j*2*pi*(s*n)/c.S);
Jt=F*X; Y0=zeros(c.B,c.T,c.S);
for k=1:c.S, Y0(:,:,k)=(H.*P(k,:))*Jt; end
% CN(0,1/rho) noise; no signal-dependent calibration.
V=(randn(size(Y0))+1j*randn(size(Y0)))/sqrt(2*rho); Y=Y0+V;
end

function D=ls_eq10(Y,X,P)
[B,T,S]=size(Y); MU=size(X,1); N=size(P,2);
Y3T=reshape(Y,B*T,S); W=Y3T*pinv(P.'); Xpinv=pinv(X);
D=zeros(B*MU,N);
for n=1:N
    Dn=reshape(W(:,n),B,T)*Xpinv; D(:,n)=Dn(:);
end
end

function [H,F]=bals_eq13_eq14(Y,X,P,maxIter,delta)
[B,T,S]=size(Y); N=size(P,2);
J=(randn(T,N)+1j*randn(T,N))/sqrt(2);
Y1T=reshape(Y,B,T*S).';
Y2T=reshape(permute(Y,[2 1 3]),T,B*S).';
for it=1:maxIter
    H=(khatri_rao(P,J)\Y1T).';
    J=(khatri_rao(P,H)\Y2T).';
    if absolute_error(Y,H,J,P)<delta, break; end
end
F=(pinv(X.')*J).';
end

function e=absolute_error(Y,H,J,P)
[~,~,S]=size(Y); e=0;
for s=1:S, R=Y(:,:,s)-(H.*P(s,:))*J.'; e=e+norm(R,'fro')^2; end
end

function v=cascaded_nmse(F,H,Fh,Hh)
A=F.'; C=Fh.'; num=0; den=0;
for n=1:size(H,2)
    a=A(:,n); b=H(:,n); c=C(:,n); d=Hh(:,n);
    p=real((a'*a)*(b'*b)); q=real((c'*c)*(d'*d));
    num=num+p+q-2*real((a'*c)*(b'*d)); den=den+p;
end
v=max(real(num),0)/max(real(den),eps);
end

function H=near_H(B,N,L,d,lambda)
H=zeros(B,N);
for l=1:L
    alpha=sqrt(B*N/L)*exp(-1j*2*pi*rand);
    H=H+alpha*nf_ula(B,d,pi*rand,lambda)*nf_upa(N,d,pi*rand,2*pi*rand,lambda)';
end
end

function F=far_F(N,M,U,L)
F=zeros(N,M*U);
for u=1:U
    Fu=zeros(N,M);
    for l=1:L
        alpha=sqrt(N*M/L)*exp(-1j*2*pi*rand);
        Fu=Fu+alpha*ff_upa(N,pi*rand,2*pi*rand)*ff_ula(M,pi*rand)';
    end
    F(:,(u-1)*M+(1:M))=Fu;
end
end

function K=khatri_rao(A,B)
if size(A,2)~=size(B,2), error('Khatri-Rao column mismatch.'); end
R=size(A,2); K=zeros(size(A,1)*size(B,1),R,'like',A+B(1,:));
for r=1:R, K(:,r)=kron(A(:,r),B(:,r)); end
end

function a=ff_ula(N,t)
n=(0:N-1).'; a=exp(1j*pi*n*sin(t))/sqrt(N);
end

function a=ff_upa(N,t,p)
[Nh,Nv]=dims(N); [h,v]=ndgrid(0:Nh-1,0:Nv-1);
a=exp(1j*pi*(h*sin(t)*cos(p)+v*sin(t)*sin(p))); a=a(:)/sqrt(N);
end

function b=nf_ula(N,d,t,lambda)
n=(1:N).'; x=lambda/2*(n-(N+1)/2);
q=-sin(t)*x+(1-sin(t)^2)/(2*d)*x.^2; r=d+q;
u=exp(-1j*2*pi/lambda*r)./r; b=u/norm(u);
end

function b=nf_upa(N,d,t,p,lambda)
[Nh,Nv]=dims(N); [h,v]=ndgrid(1:Nh,1:Nv);
x=lambda/2*(h-(Nh+1)/2); y=lambda/2*(v-(Nv+1)/2);
q=-sin(t)*cos(p).*x-sin(t)*sin(p).*y ...
    +(1-sin(t)^2*cos(p)^2)/(2*d).*x.^2 ...
    +(1-sin(t)^2*sin(p)^2)/(2*d).*y.^2 ...
    -(sin(t)^2*cos(p)*sin(p))/d.*x.*y;
r=d+q; u=exp(-1j*2*pi/lambda*r)./r; b=u(:)/norm(u(:));
end

function [Nh,Nv]=dims(N)
Nv=floor(sqrt(N)); while mod(N,Nv)~=0, Nv=Nv-1; end; Nh=N/Nv;
end
