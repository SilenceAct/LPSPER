function [normalized, parameters] = reference_normalize(X)
%REFERENCE_NORMALIZE Reproduce the normalization in the supplied demo.
%   Each sample is z-scored across bands, then each band is scaled to [0,1].

parameters.SampleMean = mean(X, 2);
parameters.SampleStd = std(X, 0, 2);
parameters.SampleStd(parameters.SampleStd == 0) = 1;
standardized = (X - parameters.SampleMean) ./ parameters.SampleStd;
parameters.FeatureMinimum = min(standardized, [], 1);
parameters.FeatureRange = max(standardized, [], 1) - ...
    parameters.FeatureMinimum;
parameters.FeatureRange(parameters.FeatureRange == 0) = 1;
normalized = (standardized - parameters.FeatureMinimum) ./ ...
    parameters.FeatureRange;
end
