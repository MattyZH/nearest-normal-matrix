function [A, iters, hist] = bierley(Y)
    m = size(Y,1);
    M = unitaryfactory(m);
    problem.M     = M;
    problem.cost  = @(U)    -npp_f(U, Y);
    problem.egrad = @(U)    -npp_grad(U, Y);
    problem.ehess = @(U, W) -npp_hess(U, W, Y, M);

    options.verbosity   = 0;
    options.Delta_bar   = 1000;
    options.maxiter     = 2000;
    options.tolgradnorm = 1e-6;
    warning('off', 'manopt:getHessian:approx');

    tl = []; rl = [];
    t0 = tic;
    options.statsfun = @(p,U,st,store) record(st);

    U0 = M.rand();

    r0 = residual_at(U0, Y);   % initial residual before any iteration

    [U, ~] = trustregions(problem, U0, options);
    if isstruct(U), U = U.U; end
    A = recoverA(U, Y);
    iters = numel(rl) - 1;

    hist.time     = [0; tl - tl(1)];
    hist.residual = [r0; norm(Y,'fro')^2 + rl];   % prepend initial residual at t=0

    function st = record(st)
        tl(end+1,1) = toc(t0);
        rl(end+1,1) = st.cost;
    end

    function r = residual_at(U, Y)
        A = recoverA(U, Y);
        r = norm(A - Y, 'fro')^2;
    end
    
    function A = recoverA(U, Y)
        if isstruct(U), U = U.U; end
        A = U * diag(diag(U'*Y*U)) * U';
    end
    
    function val = npp_f(U, Y)
        if isstruct(U), U = U.U; end
        val = sum(abs(diag(U'*Y*U)).^2);
    end
    
    function G = npp_grad(U, Y)
        if isstruct(U), U = U.U; end
        d = diag(U'*Y*U);
        G = 2*(Y'*U*diag(d) + Y*U*diag(conj(d)) - U*diag(abs(d).^2));
    end
    
    function H = npp_hess(U, W, Y, M)
        if isstruct(U), U = U.U; end
        W  = M.tangent2ambient(U, W);
        d  = diag(U'*Y*U);
        dd = diag(W'*Y*U + U'*Y*W);
        D   = diag(d);   Dc = diag(conj(d));   D2 = diag(abs(d).^2);
        dD  = diag(dd);  dDc = diag(conj(dd));
        dD2 = dD*Dc + D*dDc;
        H = 2*( Y'*W*D + Y'*U*dD + Y*W*Dc + Y*U*dDc - W*D2 - U*dD2 );
    end
end


