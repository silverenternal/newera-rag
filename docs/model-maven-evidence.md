# Model engineering with document evidence

Model Maven can use NewEra's CPU catalog as a scoped source of requirements for model design. Its shared workbench opens governed tables and quotes from a selected graph block. NewEra authorizes the records and verifies their evidence. Model Maven owns graph preview, captured-batch validation, and draft application.

## Table row lookup

Call **POST /v1/query/table/rows** with dataset_id, explicit record_ids, query, and optional limit. The query requires all normalized terms in the same row. For example, a row containing out_features and 3 matches the terms out_features 3. A neighboring row containing 3 cannot supply the match. The result includes the table's stable record ID, source metadata, one-based row and column coordinates, and bounded cell previews.

Call **POST /v1/query/table** to read the authorized table or follow continuation candidates under the same scope. Call **POST /v1/query/table/evidence** to select exact cells and **POST /v1/query/verify-evidence-pack** to check live source authorization. The table row preview locates the source cells. The verified package is constructed from the selected coordinates and the live catalog.

The workbench checks that the cited row names an existing numeric graph parameter. Application is conditional on the reviewed graph revision and a successful check using a captured model batch.

See [complex table evidence](complex-table-evidence.md) for the scan, table, and cross-page reference model.


## Typed comparison options

The same endpoint accepts parameter and optional value_kind instead of a full-text query. An option requires the exact parameter label in that row and a compatible numeric literal or Boolean. Units and prose stay as source text and can still be found by normal row search. Results include the two coordinates needed to create a live cell pack, along with the document label, row number and available column header.

Model Maven can compare several approved options on the same captured input. It preserves NewEra's proof separately from the PyTorch result and checks the live authorization again before a conditional graph change.
