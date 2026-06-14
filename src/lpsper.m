function model = lpsper(X, labels, options)
%LPSPER Learn a low-rank preserved selective projection.
%   MODEL = LPSPER(X, LABELS, OPTIONS) learns a projection from an N-by-P
%   sample matrix X and an N-by-1 vector of positive integer class labels.

if nargin < 3
    options = struct();
end
options = apply_defaults(options, struct( ...
    "NumDimensions", 30, ...
    "Lambda1", 1e-4, ...
    "Lambda2", 1e-4, ...
    "Lambda3", 1e-1, ...
    "MaxIterations", 10, ...
    "Tolerance", 1e-5, ...
    "Regularization", 1e-10, ...
    "Verbose", false, ...
    "StoreRepresentation", false, ...
    "ADMM", struct()));

validateattributes(X, {'double'}, {'2d', 'nonempty', 'finite'}, mfilename, 'X');
validateattributes(labels, {'double'}, {'vector', 'nonempty', 'finite'}, ...
    mfilename, 'labels');
labels = labels(:);
if size(X, 1) ~= numel(labels)
    error("LPSPER:SizeMismatch", ...
        "X and labels must contain the same number of samples.");
end
if any(labels <= 0) || any(labels ~= fix(labels))
    error("LPSPER:InvalidLabels", ...
        "labels must contain positive integer class IDs.");
end

validateattributes(options.NumDimensions, {'double'}, ...
    {'scalar', 'integer', 'positive'});
validateattributes(options.Lambda1, {'double'}, {'scalar', 'nonnegative'});
validateattributes(options.Lambda2, {'double'}, {'scalar', 'nonnegative'});
validateattributes(options.Lambda3, {'double'}, {'scalar', 'nonnegative'});
validateattributes(options.MaxIterations, {'double'}, ...
    {'scalar', 'integer', 'positive'});
validateattributes(options.Tolerance, {'double'}, {'scalar', 'nonnegative'});

classes = unique(labels, "stable");
numClasses = numel(classes);
numDimensions = min([options.NumDimensions, size(X, 2), size(X, 1)]);
data = X';
labelMatrix = zeros(numClasses, size(X, 1));
for index = 1:numClasses
    labelMatrix(index, labels == classes(index)) = 1;
end

[initialBasis, ~, ~] = svd(data, "econ");
projection = initialBasis(:, 1:numDimensions);
if size(initialBasis, 1) < numClasses
    error("LPSPER:TooManyClasses", ...
        "The number of classes cannot exceed the number of input features.");
end
regression = initialBasis(1:numClasses, 1:numDimensions);

objective = nan(options.MaxIterations, 1);
admmIterations = nan(options.MaxIterations, 1);
representation = [];

for iteration = 1:options.MaxIterations
    embedded = projection' * data;
    [representation, lrrInfo] = solve_low_rank_representation( ...
        embedded, options.Lambda1, options.ADMM);
    admmIterations(iteration) = lrrInfo.Iterations;

    reconstructionResidual = data - data * representation;
    projectedResidual = projection' * reconstructionResidual;
    regressionResidual = labelMatrix - regression * projection' * data;

    reconstructionWeight = 0.5 ./ ...
        sqrt(sum(projectedResidual .^ 2, 1) + eps);
    regressionWeight = 0.5 ./ ...
        sqrt(sum(regressionResidual .^ 2, 1) + eps);
    sparsityWeight = 0.5 ./ sqrt(sum(projection .^ 2, 2) + eps);

    % Orthogonal Procrustes update used by the supplied reference solver.
    crossCovariance = (labelMatrix .* regressionWeight) * data' * projection;
    [leftVectors, ~, rightVectors] = svd(crossCovariance, "econ");
    regression = leftVectors * rightVectors';

    weightedReconstruction = reconstructionResidual .* reconstructionWeight;
    weightedData = data .* regressionWeight;
    systemMatrix = weightedReconstruction * reconstructionResidual' + ...
        options.Lambda2 * weightedData * data' + ...
        options.Lambda3 * diag(sparsityWeight);
    systemMatrix = (systemMatrix + systemMatrix') / 2;
    ridgeScale = max(mean(abs(diag(systemMatrix))), 1);
    systemMatrix = systemMatrix + ...
        options.Regularization * ridgeScale * eye(size(systemMatrix));
    rightHandSide = options.Lambda2 * ...
        weightedData * labelMatrix' * regression;
    projection = systemMatrix \ rightHandSide;

    projectedResidual = projection' * reconstructionResidual;
    regressionResidual = labelMatrix - regression * projection' * data;
    objective(iteration) = ...
        sum(sqrt(sum(projectedResidual .^ 2, 1) + eps)) + ...
        options.Lambda1 * sum(svd(representation, "econ")) + ...
        options.Lambda2 * sum(sqrt(sum(regressionResidual .^ 2, 1) + eps)) + ...
        options.Lambda3 * sum(sqrt(sum(projection .^ 2, 2) + eps));

    if options.Verbose
        fprintf("LPSPER iteration %d: objective %.8g\n", ...
            iteration, objective(iteration));
    end
    if iteration > 1
        objectiveChange = abs(objective(iteration) - objective(iteration - 1));
        if objectiveChange < options.Tolerance
            break;
        end
    end
end

objective = objective(1:iteration);
admmIterations = admmIterations(1:iteration);
model = struct();
model.Projection = projection;
model.Regression = regression;
model.Classes = classes;
model.NumInputFeatures = size(X, 2);
model.Objective = objective;
model.ADMMIterations = admmIterations;
model.Options = options;
if options.StoreRepresentation
    model.Representation = representation;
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
