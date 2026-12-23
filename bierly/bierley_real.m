function [A, iters, hist] = bierley_real(Y)
    m = size(Y,1);
    M = stiefelfactory(m, m);   % O(m)
    M.retr = M.retr_polar;      % second-order (polar) retraction
    problem.M     = M;
    problem.cost  = @(Q)    -npp_g(Q, Y);
    problem.egrad = @(Q)    -npp_grad(Q, Y);
    problem.ehess = @(Q, W) -npp_hess(Q, W, Y, M);

    options.verbosity   = 0;
    options.Delta_bar   = 1000;
    options.maxiter     = 2000;
    options.tolgradnorm = 1e-6;
    warning('off', 'manopt:getHessian:approx');

    tl = []; rl = [];
    t0 = tic;
    options.statsfun = @(p,Q,st,store) record(st);

    Q0 = M.rand();
    r0 = residual_at(Q0, Y);   % initial residual before any iteration

    [Q, ~] = trustregions(problem, Q0, options);
    A = recoverA(Q, Y);
    iters = numel(rl) - 1;

    hist.time     = [0; tl - tl(1)];
    hist.residual = [r0; norm(Y,'fro')^2 + rl];

    function st = record(st)
        tl(end+1,1) = toc(t0);
        rl(end+1,1) = st.cost;
    end
end


function r = residual_at(Q, Y)
    A = recoverA(Q, Y);
    r = norm(A - Y, 'fro')^2;
end

function A = recoverA(Q, Y)
    m = size(Y,1);
    D = optimal_quasidiagonal(Q, Y, m);
    A = Q*D*Q';
end
% ---------------------------------------------------------------------
%  Reduced X = I_m formulation. 
% ---------------------------------------------------------------------

% Optimal real quasidiagonal Delta^*(Q) and its per-block active form (X = I_m).
function [D, isrot] = optimal_quasidiagonal(Q, Y, m)
    B     = Q'*Y*Q;
    D     = zeros(m);
    nb    = floor(m/2);
    isrot = false(nb,1);

    for i = 1:nb
        r1 = 2*i-1;  r2 = 2*i;

        alpha = B(r1,r1) + B(r2,r2);
        beta  = B(r1,r2) - B(r2,r1);

        rot_score = (alpha^2 + beta^2) / 2;
        dia_score = B(r1,r1)^2 + B(r2,r2)^2;

        if rot_score >= dia_score
            a = alpha / 2;   b = beta / 2;
            D(r1,r1) =  a;  D(r1,r2) = b;
            D(r2,r1) = -b;  D(r2,r2) = a;
            isrot(i) = true;
        else
            D(r1,r1) = B(r1,r1);
            D(r2,r2) = B(r2,r2);
        end
    end

    if mod(m,2) == 1
        D(m,m) = B(m,m);
    end
end

% Directional derivative delta(Delta^*) along the ambient direction W (X = I_m).
function dD = delta_quasidiagonal(Q, W, Y, m)
    dB = W'*Y*Q + Q'*Y*W;

    [~, isrot] = optimal_quasidiagonal(Q, Y, m);

    dD = zeros(m);
    for i = 1:floor(m/2)
        r1 = 2*i-1;  r2 = 2*i;
        if isrot(i)
            da = (dB(r1,r1) + dB(r2,r2)) / 2;
            db = (dB(r1,r2) - dB(r2,r1)) / 2;
            dD(r1,r1) =  da;  dD(r1,r2) = db;
            dD(r2,r1) = -db;  dD(r2,r2) = da;
        else
            dD(r1,r1) = dB(r1,r1);
            dD(r2,r2) = dB(r2,r2);
        end
    end

    if mod(m,2) == 1
        dD(m,m) = dB(m,m);
    end
end

% g(Q) = sum of the per-block maximal scores.
function val = npp_g(Q, Y)
    m = size(Y,1);
    B = Q'*Y*Q;
    val = 0;
    for i = 1:floor(m/2)
        r1 = 2*i-1;  r2 = 2*i;
        alpha = B(r1,r1) + B(r2,r2);
        beta  = B(r1,r2) - B(r2,r1);
        val = val + max( (alpha^2 + beta^2)/2, B(r1,r1)^2 + B(r2,r2)^2 );
    end
    if mod(m,2) == 1
        val = val + B(m,m)^2;
    end
end

function G = npp_grad(Q, Y)
    m = size(Y,1);
    D = optimal_quasidiagonal(Q, Y, m);
    % X = I_m in  2( X Y^T Q D + Y X^T Q D^T - X X^T Q D^T D )
    G = 2*( (Y')*Q*D + Y*Q*D' - Q*(D')*D );
end

function H = npp_hess(Q, W, Y, M)
    m = size(Y,1);
    W  = M.tangent2ambient(Q, W);
    D  = optimal_quasidiagonal(Q, Y, m);
    dD = delta_quasidiagonal(Q, W, Y, m);

    H = 2*( (Y')*W*D  + (Y')*Q*dD ...
          + Y*W*D' + Y*Q*dD' ...
          - W*(D')*D - Q*((dD')*D + (D')*dD) );
end