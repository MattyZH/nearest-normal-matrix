function [N,Q,info] = nearestNormalManopt(A,options)
% Approximate the nearest complex normal matrix using Manopt.
% use_precon: true (default) or false.
% Counts the actual Hessian and preconditioner calls.

    if nargin < 2 || isempty(options), options = struct(); end
    if ~isfield(options,'init_guess'), options.init_guess = 'schur'; end
    if ~isfield(options,'tolgradnorm'), options.tolgradnorm = 1e-6; end
    if ~isfield(options,'verbosity'), options.verbosity = 0; end
    if ~isfield(options,'use_precon'), options.use_precon = true; end

    init_guess = options.init_guess;
    use_precon = options.use_precon;
    options = rmfield(options,{'init_guess','use_precon'});

    n = size(A,1);
    I = eye(n,'like',A);
    idx = 1:n+1:n*n;

    scale = norm(A,'fro');
    if scale == 0, scale = 1; end
    A = A/scale;

    M = unitaryfactory(n);
    M.retr = @cayley;
    M.retr2 = @cayley;

    switch lower(init_guess)
        case 'schur'
            [Q0,~] = schur(A,'complex');
        case 'random'
            Q0 = M.rand();
        case 'eye'
            Q0 = I;
        otherwise
            error('Unknown initialization method.');
    end

    problem.M = M;
    problem.cost = @cost;
    problem.grad = @grad;
    problem.hess = @hess;
    if use_precon
        problem.precon = @nnm_precon;
    end

    hess_evals = 0;
    precon_evals = 0;
    [Q,~,info] = trustregions(problem,Q0,options);
    info(end).hess_evals = hess_evals;
    info(end).precon_evals = precon_evals;
    if use_precon && hess_evals > 0 && precon_evals == 0
        warning('NNM:PreconUnused','Manopt did not call the supplied preconditioner.');
    end

    lambda = scale*sum(conj(Q).*(A*Q),1);
    N = (Q.*lambda)*Q';

    function store = prepare(X,store)
        if ~isfield(store,'B')
            store.B = X'*(A*X);
        end
    end

    function store = prepareGrad(X,store)
        store = prepare(X,store);
        if ~isfield(store,'G')
            d = diag(store.B);
            store.BH = store.B';
            store.delta = d.'-d;
            T = store.BH.*store.delta;
            store.G = T'-T;
        end
    end

    function [f,store] = cost(X,store)
        store = prepare(X,store);
        S = store.B;
        S(idx) = 0;
        f = norm(S,'fro')^2;
    end

    function [g,store] = grad(X,store)
        store = prepareGrad(X,store);
        g = store.G;
    end

    function [H,store] = hess(X,O,store)
        hess_evals = hess_evals+1;
        store = prepareGrad(X,store);
        B = store.B;
        K = B*O-O*B;
        k = diag(K);
        T = K'.*store.delta + store.BH.*(k.'-k);
        W = O*store.G-2*T;
        H = (W-W')/2;
    end

    function [V,store] = nnm_precon(X,U,store)
        precon_evals = precon_evals+1;
        store = prepareGrad(X,store);
        if ~isfield(store,'pcweight')
            gap2 = abs(store.delta).^2;
            avg = mean(gap2(:));
            if avg == 0
                store.pcweight = ones(n,'like',gap2);
            else
                S = store.B;
                S(idx) = 0;
                shift = max(norm(S,'fro')^2/n,1e-8*avg);
                store.pcweight = (avg+shift)./(gap2+shift);
                store.pcweight(idx) = 1;
            end
        end
        V = store.pcweight.*U;
    end

    function Y = cayley(X,O,t)
        if nargin < 3, t = 1; end
        Y = 2*(X/(I-(t/2)*O))-X;
    end
end
