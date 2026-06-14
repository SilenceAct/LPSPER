function embedding = transform_lpsper(model, X)
%TRANSFORM_LPSPER Project samples using a fitted LPSPER model.

if size(X, 2) ~= model.NumInputFeatures
    error("LPSPER:FeatureMismatch", ...
        "X has %d features; the model expects %d.", ...
        size(X, 2), model.NumInputFeatures);
end
embedding = X * model.Projection;
end
