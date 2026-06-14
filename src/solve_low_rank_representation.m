function [Z, info] = solve_low_rank_representation(A, lambda, options)
%SOLVE_LOW_RANK_REPRESENTATION Solve the LPSPER low-rank ADMM subproblem.
%   min ||E||_2,1 + lambda*||Z||_*  subject to A = A*Z + E.

if nargin < 3
    options = struct();
end
options = apply_defaults(options, struct( ...
    "Tolerance", 1e-8, ...
    "MaxIterations", 50, ...
    "Mu", 1e-4, ...
    "MaxMu", 1e10, ...
    "Rho", 1.1));

numSamples = size(A, 2);
Z = zeros(numSamples);
E = zeros(size(A));
J = zeros(numSamples);
dualReconstruction = zeros(size(A));
dualEquality = zeros(numSamples);
gram = A' * A;
systemMatrix = gram + eye(numSamples);

for iteration = 1:options.MaxIterations
    previousZ = Z;
    previousE = E;
    previousJ = J;

    Z = systemMatrix \ ( ...
        A' * (dualReconstruction / options.Mu - E) + gram - ...
        dualEquality / options.Mu + J);
    E = prox_l21_columns( ...
        A - A * Z + dualReconstruction / options.Mu, 1 / options.Mu);
    [J, nuclearNorm] = prox_nuclear_norm( ...
        Z + dualEquality / options.Mu, lambda / options.Mu);

    reconstructionResidual = A - A * Z - E;
    equalityResidual = Z - J;
    change = max([ ...
        max(abs(Z - previousZ), [], "all"), ...
        max(abs(E - previousE), [], "all"), ...
        max(abs(J - previousJ), [], "all"), ...
        max(abs(reconstructionResidual), [], "all"), ...
        max(abs(equalityResidual), [], "all")]);

    if change < options.Tolerance
        break;
    end
    dualReconstruction = dualReconstruction + ...
        options.Mu * reconstructionResidual;
    dualEquality = dualEquality + options.Mu * equalityResidual;
    options.Mu = min(options.Rho * options.Mu, options.MaxMu);
end

info = struct();
info.Iterations = iteration;
info.Residual = sqrt(norm(reconstructionResidual, "fro") ^ 2 + ...
    norm(equalityResidual, "fro") ^ 2);
info.NuclearNorm = nuclearNorm;
end

function X = prox_l21_columns(B, threshold)
columnNorm = sqrt(sum(B .^ 2, 1));
scale = max(0, 1 - threshold ./ max(columnNorm, eps));
X = B .* scale;
end

function [X, nuclearNorm] = prox_nuclear_norm(B, threshold)
[leftVectors, singularValues, rightVectors] = svd(B, "econ");
singularValues = diag(singularValues);
keep = singularValues > threshold;
shrunk = singularValues(keep) - threshold;
if isempty(shrunk)
    X = zeros(size(B));
    nuclearNorm = 0;
else
    X = leftVectors(:, keep) * diag(shrunk) * rightVectors(:, keep)';
    nuclearNorm = sum(shrunk);
end
end

function options = apply_defaults(options, defaults)
names = fieldnames(defaults);
for index = 1:numel(names)
    name = names{index};
    if ~isfield(options, name)
        options.(name) = defaults.(name);
    end
end
end
